"""Build a Python-only SFT set (prompt/completion chat format) from Magicoder-OSS-Instruct-75K."""
import argparse

from datasets import load_dataset

SYSTEM = "You are a helpful Python coding assistant."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/python_sft")
    ap.add_argument("--max-examples", type=int, default=20000)
    ap.add_argument("--eval-size", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
    ds = ds.filter(lambda r: r["lang"] == "python" and r["problem"] and r["solution"])
    ds = ds.shuffle(seed=args.seed).select(range(min(args.max_examples, len(ds))))
    ds = ds.map(
        lambda r: {
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["problem"].strip()}],
            "completion": [{"role": "assistant", "content": r["solution"].strip()}],
        },
        remove_columns=ds.column_names,
    )
    split = ds.train_test_split(test_size=args.eval_size, seed=args.seed)
    split.save_to_disk(args.out)
    print(split)


if __name__ == "__main__":
    main()
