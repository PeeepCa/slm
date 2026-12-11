"""Stream a curated, reasoning-weighted pretraining mix, dedupe, tokenize, and write uint16 token files.

Outputs data/pretrain/{val,train}.bin plus samples.jsonl (first docs per source, for inspection) and stats.json.
"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

# Mix aims at the "cognitive core": procedures, math and worked reasoning over encyclopedic facts.
SOURCES = {
    "fineweb_edu_4plus": 0.35,
    "cosmopedia": 0.30,
    "finemath_4plus": 0.20,
    "tinygsm": 0.15,
}
COSMOPEDIA = {"auto_math_text": 0.25, "stories": 0.25, "openstax": 0.15, "wikihow": 0.15, "web_samples_v2": 0.15, "khanacademy": 0.05}


def stream(name, cfg=None):
    while True:  # restart a source if it runs out so the mix weights hold
        yield from load_dataset(name, name=cfg, split="train", streaming=True)


def fineweb_edu(min_score, config="sample-10BT"):
    for r in stream("HuggingFaceFW/fineweb-edu", config):
        if r["int_score"] >= min_score:
            yield r["text"]


def cosmopedia(rng):
    its = {k: stream("HuggingFaceTB/cosmopedia", k) for k in COSMOPEDIA}
    keys, weights = list(COSMOPEDIA), list(COSMOPEDIA.values())
    while True:
        yield next(its[rng.choices(keys, weights)[0]])["text"]


def finemath():
    for r in stream("HuggingFaceTB/finemath", "finemath-4plus"):
        yield r["text"]


def tinygsm():
    for r in stream("TinyGSM/TinyGSM"):
        yield f"Question: {r['question'].strip()}\n\nSolution in Python:\n{r['code'].strip()}"


def mixed(rng, min_score, fineweb_config="sample-10BT", skip=None):
    """Weights are token shares: always draw from the source furthest below its target (docs differ ~10x in length).

    skip: {source: docs} already used by an earlier run (its stats.json), so a continuation sees new documents.
    """
    its = {"fineweb_edu_4plus": fineweb_edu(min_score, fineweb_config), "cosmopedia": cosmopedia(rng), "finemath_4plus": finemath(), "tinygsm": tinygsm()}
    for src, n in (skip or {}).items():
        for _ in range(n):
            next(its[src])
    chars = Counter({k: 1 for k in SOURCES})
    while True:
        total = sum(chars.values())
        src = min(SOURCES, key=lambda k: chars[k] / total - SOURCES[k])
        text = next(its[src])
        chars[src] += len(text)
        yield src, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--out", default="data/pretrain")
    ap.add_argument("--tokens", type=float, default=2e9)
    ap.add_argument("--val-tokens", type=float, default=5e6)
    ap.add_argument("--min-edu-score", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--samples-per-source", type=int, default=50)
    ap.add_argument("--fineweb-config", default="sample-10BT", help="sample-100BT for continuations: 10BT has only ~1.4B tokens at score 4+")
    ap.add_argument("--skip-from", default=None, help="stats.json of an earlier run: skip the docs it used (not FineWeb if the config changed)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    assert len(tok) < 2**16
    eos = tok.eos_token_id
    rng = random.Random(args.seed)

    seen, dupes = set(), 0
    src_tokens, src_docs = Counter(), Counter()
    samples = open(f"{args.out}/samples.jsonl", "w")
    files = [(open(f"{args.out}/val.bin", "wb"), args.val_tokens), (open(f"{args.out}/train.bin", "wb"), args.tokens)]
    idx, written, batch = 0, 0, []

    def write_stats():
        json.dump({"tokens": dict(src_tokens), "docs": dict(src_docs), "exact_dupes_dropped": dupes,
                   "token_share": {k: round(v / max(1, sum(src_tokens.values())), 4) for k, v in src_tokens.items()}},
                  open(f"{args.out}/stats.json", "w"), indent=2)

    skip = json.load(open(args.skip_from))["docs"] if args.skip_from else None
    if skip and args.fineweb_config != "sample-10BT":
        skip.pop("fineweb_edu_4plus", None)
    for src, text in mixed(rng, args.min_edu_score, args.fineweb_config, skip):
        h = hashlib.blake2b(" ".join(text.split()).lower().encode(), digest_size=8).digest()
        if h in seen:
            dupes += 1
            continue
        seen.add(h)
        if src_docs[src] < args.samples_per_source:
            samples.write(json.dumps({"source": src, "text": text}) + "\n")
        batch.append((src, text))
        if len(batch) < args.batch:
            continue
        ids = tok([t for _, t in batch], add_special_tokens=False)["input_ids"]
        for (s, _), doc in zip(batch, ids):
            src_tokens[s] += len(doc) + 1
            src_docs[s] += 1
        batch = []
        arr = np.fromiter((t for doc in ids for t in (*doc, eos)), dtype=np.uint16)
        f, target = files[idx]
        f.write(arr.tobytes())
        f.flush()
        written += len(arr)
        if written >= target:
            f.close()
            print(f"{f.name}: {written} tokens", flush=True)
            idx, written = idx + 1, 0
            if idx == len(files):
                break
        elif written // 20_000_000 != (written - len(arr)) // 20_000_000:
            print(f"{f.name}: {written / 1e6:.0f}M tokens", flush=True)
            write_stats()
    samples.close()
    write_stats()


if __name__ == "__main__":
    main()
