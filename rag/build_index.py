"""Build an offline Wikipedia search index (SQLite FTS5, BM25) for mishka RAG on a Raspberry Pi.

Splits each article into ~150-word chunks along paragraph boundaries; each chunk keeps its article title.
Default source: Simple English Wikipedia (~250k articles, index ~1-2 GB).
"""
import argparse
import os
import sqlite3

from datasets import load_dataset


def chunks(text, words=150):
    buf = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        buf.extend(para.split())
        if len(buf) >= words:
            yield " ".join(buf)
            buf = []
    if len(buf) >= 20:
        yield " ".join(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", default="20231101.simple", help="wikimedia/wikipedia config, e.g. 20231101.en for full English")
    ap.add_argument("--out", default="rag/wiki_simple.db")
    ap.add_argument("--words", type=int, default=150)
    args = ap.parse_args()

    if os.path.exists(args.out):
        os.remove(args.out)
    db = sqlite3.connect(args.out)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE VIRTUAL TABLE chunks USING fts5(title, text, tokenize='porter unicode61')")

    ds = load_dataset("wikimedia/wikipedia", args.wiki, split="train")
    rows, n = [], 0
    for art in ds:
        for c in chunks(art["text"], args.words):
            rows.append((art["title"], c))
        if len(rows) >= 50_000:
            db.executemany("INSERT INTO chunks VALUES (?, ?)", rows)
            n += len(rows)
            rows = []
            print(f"{n} chunks", flush=True)
    db.executemany("INSERT INTO chunks VALUES (?, ?)", rows)
    n += len(rows)
    db.commit()
    db.execute("INSERT INTO chunks(chunks) VALUES ('optimize')")
    db.commit()
    db.execute("VACUUM")
    db.close()
    print(f"done: {len(ds)} articles, {n} chunks, {os.path.getsize(args.out) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
