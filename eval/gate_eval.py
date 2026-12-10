"""Score a model as it ships: a GGUF served by llama-server, not the bf16 checkpoint.

GSM8K test (first -n problems, code run by rag/calc.py) + 100 fact questions with Wikipedia RAG (eval/rag_questions.jsonl).
Greedy decoding. Prints one JSON line, e.g. {"gsm8k": 24, "gsm8k_n": 200, "rag": 61, "rag_n": 100}.

  llama-server -m gguf/x-q8_0.gguf -c 2048 --port 8080 &
  python eval/gate_eval.py --server http://127.0.0.1:8080
"""
import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rag"))
import calc  # noqa: E402
from ask import ask_llm, search  # noqa: E402


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return float(nums[-1].replace(",", "")) if nums else None


def math_answer(reply):
    """The value of the program in the reply, else the last number in it."""
    code = calc.extract(reply)
    try:
        return float(calc.run(code)) if code else last_number(reply)
    except Exception:
        return None


def has_keyword(reply, keywords):
    # Whole words only, so "au" (gold) does not match "because".
    return any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", reply.lower()) for k in keywords)


def gsm8k_score(server, n):
    from datasets import load_dataset
    right = 0
    for p in load_dataset("openai/gsm8k", "main", split="test").select(range(n)):
        gold = float(p["answer"].split("####")[-1].strip().replace(",", ""))
        pred = math_answer(ask_llm(server, p["question"], 256, 0.0))
        right += pred is not None and abs(pred - gold) < 1e-4
    return right


def rag_score(server, db_path, questions):
    db = sqlite3.connect(db_path)
    right = 0
    for q in questions:
        context = "\n\n".join(f"{t}: {x}" for t, x in search(db, q["question"], 2))
        reply = ask_llm(server, f"Context:\n{context}\n\nQuestion: {q['question']}", 150, 0.0)
        right += has_keyword(reply, q["keywords"])
    return right


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--db", default=str(ROOT / "rag/wiki_simple.db"))
    ap.add_argument("--questions", default=str(ROOT / "eval/rag_questions.jsonl"))
    ap.add_argument("-n", type=int, default=200, help="GSM8K test problems")
    args = ap.parse_args()

    questions = [json.loads(line) for line in open(args.questions)]
    result = {"gsm8k": gsm8k_score(args.server, args.n), "gsm8k_n": args.n,
              "rag": rag_score(args.server, args.db, questions), "rag_n": len(questions)}
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
