"""Stage 2: full SFT of the pretrained model on UltraChat + OpenHermes-2.5 + TinyStories (ChatML, assistant-only loss)."""
import argparse

import torch
from datasets import concatenate_datasets, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

# ChatML with {% generation %} markers so TRL can mask everything but assistant turns.
CHATML = (
    "{% for m in messages %}"
    "{% if m['role'] == 'assistant' %}<|im_start|>assistant\n{% generation %}{{ m['content'] }}<|im_end|>{% endgeneration %}\n"
    "{% else %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
HERMES_ROLES = {"system": "system", "human": "user", "gpt": "assistant"}


def ultrachat(n, seed):
    ds = load_dataset("openbmb/UltraChat", split="train").shuffle(seed=seed).select(range(n))
    roles = ["user", "assistant"]
    return ds.map(
        lambda r: {"messages": [{"role": roles[i % 2], "content": t} for i, t in enumerate(r["data"])]},
        remove_columns=ds.column_names,
    )


def openhermes(n, seed):
    ds = load_dataset("teknium/OpenHermes-2.5", split="train").shuffle(seed=seed).select(range(n))
    return ds.map(
        lambda r: {"messages": [{"role": HERMES_ROLES[c["from"]], "content": c["value"]} for c in r["conversations"]]},
        remove_columns=ds.column_names,
    )


def tinystories(n, seed):
    ds = load_dataset("roneneldan/TinyStories", split="train").shuffle(seed=seed).select(range(n))
    return ds.map(
        lambda r: {"messages": [{"role": "user", "content": "Write a short story for a young child."},
                                {"role": "assistant", "content": r["text"].strip()}]},
        remove_columns=ds.column_names,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/mishka-33m-base/final")
    ap.add_argument("--out", default="runs/mishka-33m")
    ap.add_argument("--ultrachat", type=int, default=200_000)
    ap.add_argument("--openhermes", type=int, default=300_000)
    ap.add_argument("--tinystories", type=int, default=50_000)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=-1, help="override epochs, e.g. for a smoke test")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.chat_template = CHATML
    tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.eos_token = "<|im_end|>"  # chat turns end here, so generation stops after the reply
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.resize_token_embeddings(len(tok))

    data = concatenate_datasets([
        ultrachat(args.ultrachat, args.seed),
        openhermes(args.openhermes, args.seed),
        tinystories(args.tinystories, args.seed),
    ]).shuffle(seed=args.seed)
    data = data.train_test_split(test_size=1000, seed=args.seed)

    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.02,  # <1 means a fraction of total steps
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=True,
        max_length=args.max_length,
        packing=True,
        assistant_only_loss=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=1000,
        save_steps=1000,
        save_total_limit=3,
        report_to="tensorboard",
        seed=args.seed,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=data["train"], eval_dataset=data["test"], processing_class=tok)
    resume = any(p.name.startswith("checkpoint-") for p in __import__("pathlib").Path(args.out).glob("*"))
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(f"{args.out}/final")
    # Ship a plain ChatML template: llama.cpp and others don't know the {% generation %} tag.
    tok.chat_template = CHATML.replace("{% generation %}", "").replace("{% endgeneration %}", "")
    tok.save_pretrained(f"{args.out}/final")


if __name__ == "__main__":
    main()
