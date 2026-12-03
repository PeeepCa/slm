"""Round 3: DPO of a chat model on UltraFeedback (binarized), to cut rambling and repetition."""
import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/mishka-135m-grounded/final")
    ap.add_argument("--out", default="runs/mishka-135m-v2")
    ap.add_argument("--pairs", type=int, default=40_000)
    ap.add_argument("--min-margin", type=float, default=1.0, help="drop pairs whose ratings are this close")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=-1, help="override epochs, e.g. for a smoke test")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    ds = ds.filter(lambda r: r["score_chosen"] - r["score_rejected"] >= args.min_margin)
    ds = ds.shuffle(seed=args.seed).select(range(min(args.pairs, len(ds))))
    # Conversational preference format: prompt turns, then the chosen/rejected assistant turn.
    ds = ds.map(
        lambda r: {"prompt": r["chosen"][:-1], "chosen": r["chosen"][-1:], "rejected": r["rejected"][-1:]},
        remove_columns=ds.column_names,
    )
    test = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs").shuffle(seed=args.seed).select(range(500))
    test = test.map(
        lambda r: {"prompt": r["chosen"][:-1], "chosen": r["chosen"][-1:], "rejected": r["rejected"][-1:]},
        remove_columns=test.column_names,
    )

    cfg = DPOConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,  # <1 means a fraction of total steps
        beta=args.beta,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        max_length=args.max_length,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=100,
        save_total_limit=2,
        report_to="tensorboard",
        seed=args.seed,
    )
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, eval_dataset=test, processing_class=tok)
    resume = any(p.name.startswith("checkpoint-") for p in Path(args.out).glob("*"))
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(f"{args.out}/final")
    tok.save_pretrained(f"{args.out}/final")


if __name__ == "__main__":
    main()
