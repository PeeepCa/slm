"""One round of expert iteration: sample Python programs for word problems, keep the ones rag/calc.py verifies.

GSM8K *train* only (the test split is the gate in expert_iter.sh). For each problem, sample -k programs, run them,
keep one correct program (shortest, ties broken by sampling order) and write it as a ChatML example to --out.

--field adds problems the Pi logged (rag/ask.py --log). They have no gold answer, so a program is kept only when
at least --min-agree of the Pi's runs and of these samples agree on the same value (self-consistency, weaker
than a gold check; leave it off to use gold answers only).
"""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rag"))
import calc  # noqa: E402


def run_value(code):
    """Program result as a rounded float, or None if it doesn't run."""
    try:
        return round(float(calc.run(code)), 4)
    except Exception:
        return None


def pick(codes, values, target):
    """Shortest distinct program whose value equals target."""
    ok = {c.strip() for c, v in zip(codes, values) if v is not None and target is not None and abs(v - target) < 1e-4}
    return min(ok, key=len) if ok else None


def majority(values, min_agree):
    counts = Counter(v for v in values if v is not None)
    if not counts:
        return None
    value, count = counts.most_common(1)[0]
    return value if count >= min_agree else None


def sample(model, tok, questions, k, batch, temperature, max_new_tokens):
    """k replies per question, as lists of code strings (None where the reply has no code block)."""
    out = []
    for i in range(0, len(questions), batch):
        chunk = questions[i:i + batch]
        prompts = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
                   for q in chunk]
        ids = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**ids, do_sample=True, temperature=temperature, top_p=0.95, num_return_sequences=k,
                                 max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        replies = tok.batch_decode(gen[:, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        for j in range(len(chunk)):
            out.append([calc.extract(r) for r in replies[j * k:(j + 1) * k]])
        print(f"sampled {min(i + batch, len(questions))}/{len(questions)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("-k", type=int, default=8, help="samples per problem")
    ap.add_argument("--limit", type=int, default=0, help="first N train problems only, e.g. for a smoke test")
    ap.add_argument("--field", default=None, help="jsonl logged by rag/ask.py --log on the Pi")
    ap.add_argument("--min-agree", type=int, default=3, help="field problems: runs that must agree on the value")
    ap.add_argument("--batch", type=int, default=32, help="problems per generate call")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()

    train = load_dataset("openai/gsm8k", "main", split="train")
    if args.limit:
        train = train.select(range(args.limit))
    questions = [r["question"].strip() for r in train]
    golds = [float(r["answer"].split("####")[-1].strip().replace(",", "")) for r in train]
    field = [json.loads(line) for line in open(args.field)] if args.field else []

    codes = sample(model, tok, questions + [f["question"] for f in field], args.k, args.batch, args.temperature,
                   args.max_new_tokens)
    with ThreadPoolExecutor(8) as pool:  # each run is its own interpreter process
        values = [list(pool.map(lambda c: run_value(c) if c else None, cs)) for cs in codes]

    rows, solved = [], 0
    for q, gold, cs, vs in zip(questions, golds, codes, values):
        best = pick(cs, vs, gold)
        if best:
            solved += 1
            rows.append((q, best))
    field_kept = 0
    for f, cs, vs in zip(field, codes[len(questions):], values[len(questions):]):
        target = majority([round(float(v), 4) if v is not None else None for v in f.get("values", [])] + vs, args.min_agree)
        best = pick(cs, vs, target)
        if best:
            field_kept += 1
            rows.append((f["question"], best))

    with open(args.out, "w") as fh:
        for q, code in rows:
            fh.write(json.dumps({"messages": [{"role": "user", "content": q},
                                              {"role": "assistant", "content": f"```python\n{code}\n```"}]}) + "\n")
    print(json.dumps({"train_solved": solved, "train_n": len(questions), "field_kept": field_kept,
                      "field_n": len(field), "examples": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
