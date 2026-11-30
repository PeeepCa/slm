"""Stream FineWeb-Edu + Cosmopedia, tokenize, and write uint16 token files (data/pretrain/{val,train}.bin) for pretraining."""
import argparse
import os

import numpy as np
from datasets import interleave_datasets, load_dataset
from transformers import AutoTokenizer

COSMOPEDIA_SUBSETS = ["web_samples_v2", "web_samples_v1", "stanford", "stories", "wikihow", "openstax", "khanacademy", "auto_math_text"]


def text_stream(seed):
    fineweb = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    cosmo = [load_dataset("HuggingFaceTB/cosmopedia", name=s, split="train", streaming=True) for s in COSMOPEDIA_SUBSETS]
    cosmo = interleave_datasets([c.select_columns(["text"]) for c in cosmo], seed=seed, stopping_strategy="all_exhausted")
    # Roughly the FineWeb-Edu / synthetic ratio SmolLM used.
    return interleave_datasets(
        [fineweb.select_columns(["text"]), cosmo], probabilities=[0.7, 0.3], seed=seed, stopping_strategy="all_exhausted"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--out", default="data/pretrain")
    ap.add_argument("--tokens", type=float, default=2e9)
    ap.add_argument("--val-tokens", type=float, default=5e6)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    assert len(tok) < 2**16
    eos = tok.eos_token_id

    files = [(open(f"{args.out}/val.bin", "wb"), args.val_tokens), (open(f"{args.out}/train.bin", "wb"), args.tokens)]
    idx, written, texts = 0, 0, []
    for row in text_stream(args.seed):
        texts.append(row["text"])
        if len(texts) < args.batch:
            continue
        ids = tok(texts, add_special_tokens=False)["input_ids"]
        texts = []
        arr = np.fromiter((t for doc in ids for t in (*doc, eos)), dtype=np.uint16)
        f, target = files[idx]
        f.write(arr.tobytes())
        written += len(arr)
        if written >= target:
            f.close()
            print(f"{f.name}: {written} tokens", flush=True)
            idx, written = idx + 1, 0
            if idx == len(files):
                break
        elif written // 20_000_000 != (written - len(arr)) // 20_000_000:
            print(f"{f.name}: {written / 1e6:.0f}M tokens", flush=True)


if __name__ == "__main__":
    main()
