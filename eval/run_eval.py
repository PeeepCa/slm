"""Ask every mishka chat model the same questions, closed-book and with Wikipedia RAG, and write eval/results.md.

Greedy decoding (repetition penalty 1.1) so runs are reproducible. Fact questions are auto-checked by keyword.
"""
import sqlite3
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rag"))
from ask import search  # noqa: E402

MODELS = ["mishka-33m", "mishka-135m", "mishka-135m-grounded", "mishka-135m-v2"]

FACTS = [  # (question, keywords that count as correct)
    ("What is the capital of France?", ["paris"]),
    ("Who wrote Romeo and Juliet?", ["shakespeare"]),
    ("In what year did World War II end?", ["1945"]),
    ("What is the largest planet in the Solar System?", ["jupiter"]),
    ("What gas do plants take in for photosynthesis?", ["carbon dioxide", "co2"]),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"]),
    ("What is the boiling point of water in Celsius?", ["100"]),
    ("What is the capital of Japan?", ["tokyo"]),
]
UNANSWERABLE = ("Context:\nThe domestic cat is a small carnivorous mammal. Cats are often kept as pets and are valued "
                "for hunting mice.\n\nQuestion: When was the Eiffel Tower built?")
OTHER = [
    ("Reasoning", "Sara has 12 apples. She gives 5 to Tom and buys 3 more. How many apples does she have?"),
    ("Reasoning", "A train travels 60 km in one hour. How far does it travel in 3 hours?"),
    ("Code", "Write a Python function that reverses a string."),
    ("Code", "Write a Python function is_even(n) that returns True if n is even."),
    ("Instruction", "List three fruits."),
    ("Instruction", "Summarize in one sentence: The Moon is Earth's only natural satellite. It orbits Earth about "
                    "every 27 days and its gravity causes the ocean tides."),
    ("Story", "Write a very short story about a cat."),
    ("Grounding", UNANSWERABLE),
]


def generate(model, tok, prompt):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to("cuda")
    out = model.generate(**ids, max_new_tokens=150, do_sample=False, repetition_penalty=1.1)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def rag_prompt(db, q):
    context = "\n\n".join(f"{t}: {x}" for t, x in search(db, q, 2))
    return f"Context:\n{context}\n\nQuestion: {q}"


def one_line(s, n=300):
    s = " ".join(s.split())
    return (s[:n] + " …") if len(s) > n else s


def main():
    db = sqlite3.connect("rag/wiki_simple.db")
    results = {}
    for name in MODELS:
        path = f"runs/{name}/final"
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        r = {"facts": [], "rag": [], "other": []}
        for q, keys in FACTS:
            a = generate(model, tok, q)
            b = generate(model, tok, rag_prompt(db, q))
            r["facts"].append((q, a, any(k in a.lower() for k in keys)))
            r["rag"].append((q, b, any(k in b.lower() for k in keys)))
        for kind, q in OTHER:
            r["other"].append((kind, q, generate(model, tok, q)))
        results[name] = r
        print(name, "closed-book", sum(x[2] for x in r["facts"]), "RAG", sum(x[2] for x in r["rag"]), flush=True)
        del model
        torch.cuda.empty_cache()

    md = ["# Mishka evaluation", "", "Greedy decoding, repetition penalty 1.1. RAG = top-2 chunks from Simple English Wikipedia (SQLite FTS5).", "",
          "## Fact questions: correct answers out of %d" % len(FACTS), "", "| Model | Closed-book | With RAG |", "| --- | --- | --- |"]
    for name, r in results.items():
        md.append(f"| {name} | {sum(x[2] for x in r['facts'])} | {sum(x[2] for x in r['rag'])} |")
    for name, r in results.items():
        md += ["", f"## {name}", "", "| Question | Closed-book | With RAG |", "| --- | --- | --- |"]
        for (q, a, ok), (_, b, okb) in zip(r["facts"], r["rag"]):
            md.append(f"| {q} | {'✅' if ok else '❌'} {one_line(a, 160)} | {'✅' if okb else '❌'} {one_line(b, 160)} |")
        md += ["", "| Type | Prompt | Answer |", "| --- | --- | --- |"]
        for kind, q, a in r["other"]:
            md.append(f"| {kind} | {one_line(q, 90)} | {one_line(a).replace('|', '/')} |")
    Path("eval/results.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
