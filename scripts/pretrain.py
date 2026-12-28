"""Pretrain a small Llama-style model from scratch on the token files from prepare_pretrain_data.py, sized for a Jetson AGX Orin 64 GB."""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


class TokenStream(IterableDataset):
    """Reads each train.bin front to back in seq_len chunks, one file after another.
    Only the last file may still be growing (data prep running): the stream waits for it."""

    def __init__(self, paths, seq_len):
        self.paths, self.seq_len = paths, seq_len

    def __iter__(self):
        chunk = self.seq_len * 2  # uint16
        for i, path in enumerate(self.paths):
            last, pos = i == len(self.paths) - 1, 0
            with open(path, "rb") as f:
                while True:
                    if os.path.getsize(path) - pos < chunk:
                        if not last:
                            break
                        time.sleep(5)
                        continue
                    f.seek(pos)
                    ids = torch.from_numpy(np.frombuffer(f.read(chunk), dtype=np.uint16).astype(np.int64))
                    pos += chunk
                    yield {"input_ids": ids, "labels": ids}


class TokenChunks(Dataset):
    def __init__(self, path, seq_len, n):
        data = np.fromfile(path, dtype=np.uint16)
        self.chunks = data[: min(n, len(data) // seq_len) * seq_len].reshape(-1, seq_len).astype(np.int64)

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        ids = torch.from_numpy(self.chunks[i])
        return {"input_ids": ids, "labels": ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=None, help="config + tokenizer to copy (weights are NOT loaded); default from --size")
    ap.add_argument("--size", choices=["33m", "135m", "360m"], default="33m",
                    help="33m shrinks the SmolLM2-135M config; 135m/360m copy SmolLM2-135M/360M")
    ap.add_argument("--data", nargs="+", default=["data/pretrain"],
                    help="token dirs, read in order; eval uses the last dir's val.bin")
    ap.add_argument("--init-from", default=None, help="continue pretraining from these weights instead of random init")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tokens", type=float, default=2e9)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (faster steps after warm-up)")
    ap.add_argument("--liger", action="store_true", help="Liger kernels: fused RMSNorm/RoPE/SwiGLU and a fused linear+cross-entropy that never materializes the full logits")
    ap.add_argument("--save-steps", type=int, default=250)
    args = ap.parse_args()
    args.arch = args.arch or ("HuggingFaceTB/SmolLM2-360M" if args.size == "360m" else "HuggingFaceTB/SmolLM2-135M")

    tok = AutoTokenizer.from_pretrained(args.arch)
    config = AutoConfig.from_pretrained(args.arch)
    if args.size == "33m":
        # ~33M params with SmolLM2's 49k vocab (tied embeddings are ~19M of it).
        config.update(dict(hidden_size=384, intermediate_size=1024, num_hidden_layers=8,
                           num_attention_heads=6, num_key_value_heads=2, tie_word_embeddings=True))
    args.out = args.out or f"runs/mishka-{args.size}-base"
    config.max_position_embeddings = max(config.max_position_embeddings, args.seq_len)
    # fp32 master weights; bf16 autocast via TrainingArguments.
    if args.init_from:
        model = AutoModelForCausalLM.from_pretrained(args.init_from, dtype=torch.float32, attn_implementation="sdpa")
    else:
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    print(f"params: {model.num_parameters() / 1e6:.1f}M")

    tokens_per_step = args.seq_len * args.batch_size * args.grad_accum
    max_steps = int(args.tokens // tokens_per_step)
    print(f"{tokens_per_step} tokens/step, {max_steps} steps")

    targs = TrainingArguments(
        output_dir=args.out,
        max_steps=max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="warmup_stable_decay",
        lr_scheduler_kwargs={"num_decay_steps": max(1, max_steps // 10)},
        warmup_steps=min(500, max_steps // 20),
        weight_decay=0.01,
        optim="adamw_torch_fused",
        torch_compile=args.compile,
        use_liger_kernel=args.liger,
        adam_beta2=0.95,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        report_to="tensorboard",
        dataloader_num_workers=0,
        seed=args.seed,
    )
    while os.path.getsize(f"{args.data[-1]}/train.bin") == 0:  # val.bin is complete once train.bin starts
        time.sleep(10)
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=TokenStream([f"{d}/train.bin" for d in args.data], args.seq_len),
        eval_dataset=TokenChunks(f"{args.data[-1]}/val.bin", args.seq_len, 256),
    )
    resume = any(p.name.startswith("checkpoint-") for p in Path(args.out).glob("*"))
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(f"{args.out}/final")
    tok.save_pretrained(f"{args.out}/final")


if __name__ == "__main__":
    main()
