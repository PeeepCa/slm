"""Word-problem accuracy on GSM8K test problems: the model's own arithmetic vs. Python run by rag/calc.py."""
import argparse
import re
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rag"))
import calc  # noqa: E402


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return float(nums[-1].replace(",", "")) if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("-n", type=int, default=100)
    args = ap.parse_args()

    probs = load_dataset("openai/gsm8k", "main", split="test").select(range(args.n))
    for path in args.models:
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        right = ran = 0
        for p in probs:
            gold = float(p["answer"].split("####")[-1].strip().replace(",", ""))
            ids = tok.apply_chat_template([{"role": "user", "content": p["question"]}], add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True).to("cuda")
            out = model.generate(**ids, max_new_tokens=256, do_sample=False, repetition_penalty=1.05)
            reply = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            code = calc.extract(reply)
            try:
                pred = float(calc.run(code)) if code else last_number(reply)
                ran += bool(code)
            except Exception:
                pred = None
            right += pred is not None and abs(pred - gold) < 1e-4
        print(f"{path}: {right}/{args.n} correct ({100 * right / args.n:.0f}%), answered with code {ran}/{args.n}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
