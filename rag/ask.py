"""Ask mishka a question grounded in offline Wikipedia. Standard library only, so it runs as-is on a Raspberry Pi.

Start the model first:  llama-server -m mishka-135m-grounded-q8_0.gguf -c 2048 --port 8080
Then:                   python3 rag/ask.py "What is the capital of France?"
"""
import argparse
import json
from collections import Counter
import re
import sqlite3
import time
import urllib.request

import calc

STOPWORDS = set("""a an the is are was were be been being of in on at to for from by with about as into and or not no
what which who whom whose when where why how do does did can could would should will shall may might must
i you he she it we they me him her us them my your his its our their this that these those there here
tell explain describe give list name please""".split())


def search(db, question, k):
    words = [w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in STOPWORDS]
    if not words:
        return []
    query = " OR ".join(f'"{w}"' for w in words)
    # Title matches count 5x: "capital of France" should prefer the France article.
    sql = "SELECT title, text, n, bm25(chunks, 5.0, 1.0) FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks, 5.0, 1.0) LIMIT 200"
    rows = db.execute(sql, (query,)).fetchall()
    # bm25 is negative (lower is better); an article's lead paragraph usually holds the key facts, so boost it.
    # An article whose whole title appears in the question ("Romeo and Juliet") is usually the right one, so boost it more.
    asked = " " + " ".join(re.findall(r"[a-z0-9]+", question.lower())) + " "
    rows.sort(key=lambda r: r[3] * (1.5 if r[2] == 0 else 1.0)
              * (2.0 if " " + " ".join(re.findall(r"[a-z0-9]+", r[0].lower())) + " " in asked else 1.0))
    return [(title, text) for title, text, _, _ in rows[:k]]


def ask_llm(server, prompt, max_tokens, temperature):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "top_p": 0.9, "repeat_penalty": 1.1}
    req = urllib.request.Request(f"{server}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def run_value(code):
    """Numeric value of a program, or None if there is no program or it fails."""
    try:
        v = calc.run(code) if code else None
        return round(float(v), 4) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--db", default="rag/wiki_simple.db")
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("-k", type=int, default=2, help="chunks to put in the context")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--no-rag", action="store_true", help="ask without context, e.g. for math questions")
    ap.add_argument("--show-context", action="store_true")
    ap.add_argument("--samples", type=int, default=1, help="math: run this many programs and take the majority answer")
    ap.add_argument("--log", default=None, help="math: append question + run results here (jsonl) for training rounds")
    args = ap.parse_args()

    t0 = time.time()
    if args.no_rag:
        prompt = args.question
    else:
        hits = search(sqlite3.connect(args.db), args.question, args.k)
        context = "\n\n".join(f"{title}: {text}" for title, text in hits)
        prompt = f"Context:\n{context}\n\nQuestion: {args.question}"
        if args.show_context:
            print(f"--- context ({time.time() - t0:.2f}s search)\n{context}\n---")
    t1 = time.time()
    reply = ask_llm(args.server, prompt, args.max_tokens, args.temperature)
    print(reply)
    code = calc.extract(reply)
    if code:  # math questions come back as a small program; run it instead of trusting mental arithmetic
        values = [run_value(code)]
        for _ in range(args.samples - 1):  # best-of-n: more programs at a higher temperature, majority vote
            values.append(run_value(calc.extract(ask_llm(args.server, prompt, args.max_tokens, max(args.temperature, 0.7)))))
        counts = Counter(v for v in values if v is not None)
        if counts:
            value, agree = counts.most_common(1)[0]
            print(f"Answer: {calc.fmt(value)}" + (f" ({agree}/{len(values)} runs agree)" if len(values) > 1 else ""))
        else:
            print("(could not run the calculation)")
        if args.log:
            with open(args.log, "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "question": args.question, "values": values}) + "\n")
    print(f"[{time.time() - t1:.1f}s generation]")


if __name__ == "__main__":
    main()
