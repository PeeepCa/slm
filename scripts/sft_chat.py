"""Full SFT in ChatML with assistant-only loss.

--mix chat:     round 1 on the base model: UltraChat + OpenHermes-2.5 + TinyStories.
--mix grounded: round 2 on the chat model: answer-from-context (SQuAD v2, RAG-12k, Dolly) + short Python, with ~20% chat replay.
--mix chat2:    patch on mishka-135m-math: small talk, identity, short Python, cleaned UltraChat, refusals filtered,
                math replay.
--mix chat3:    stronger version of chat2 (small talk ~30% of a small mix, run with more epochs and a higher lr).
--mix clean:    round 1 redo on a base model: cleaned UltraChat 200k, OpenHermes without refusals, small talk + identity,
                tiny Python, TinyStories, so no "as an AI" habits form in the first place.
--mix math:     round 2 on the chat model, math only: word problems as Python (TinyGSM + GSM8K), ~45% chat replay.
--mix v3:       round 2 redo: multi-passage contexts with ~10% unanswerable, word problems answered as Python
                (run by rag/calc.py), short Python tasks, ~25% chat replay.
--mix selftrain: expert iteration: verified programs from scripts/sample_verify.py (--data), ~50% chat replay.
"""
import argparse
import ast
import re
import random
import sys
from itertools import islice
from pathlib import Path

import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rag"))
import calc  # noqa: E402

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


def context_prompt(context, question):
    return f"Context:\n{context.strip()}\n\nQuestion: {question.strip()}"


def squad(n, seed):
    ds = load_dataset("rajpurkar/squad_v2", split="train").shuffle(seed=seed).select(range(n))
    return ds.map(
        lambda r: {"messages": [
            {"role": "user", "content": context_prompt(r["context"], r["question"])},
            # Unanswerable questions teach it to stay grounded instead of guessing.
            {"role": "assistant", "content": r["answers"]["text"][0] if r["answers"]["text"] else "The context does not say."},
        ]},
        remove_columns=ds.column_names,
    )


def rag12k(seed):
    ds = load_dataset("neural-bridge/rag-dataset-12000", split="train").shuffle(seed=seed)
    ds = ds.filter(lambda r: r["context"] and r["question"] and r["answer"])
    return ds.map(
        lambda r: {"messages": [{"role": "user", "content": context_prompt(r["context"], r["question"])},
                                {"role": "assistant", "content": r["answer"].strip()}]},
        remove_columns=ds.column_names,
    )


def dolly(seed):
    ds = load_dataset("databricks/databricks-dolly-15k", split="train").shuffle(seed=seed)
    return ds.map(
        lambda r: {"messages": [
            {"role": "user", "content": context_prompt(r["context"], r["instruction"]) if r["context"].strip() else r["instruction"].strip()},
            {"role": "assistant", "content": r["response"].strip()},
        ]},
        remove_columns=ds.column_names,
    )


def python_instructions(seed):
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train").shuffle(seed=seed)
    return ds.map(
        lambda r: {"messages": [
            {"role": "user", "content": r["instruction"].strip() + (f"\n\nInput: {r['input'].strip()}" if r["input"].strip() else "")},
            {"role": "assistant", "content": r["output"].strip()},
        ]},
        remove_columns=ds.column_names,
    )


def squad_multi(n, unanswerable_share, seed):
    """Gold paragraph plus a distractor paragraph in random order, like real search results."""
    ds = load_dataset("rajpurkar/squad_v2", split="train").shuffle(seed=seed)
    answerable = ds.filter(lambda r: len(r["answers"]["text"]) > 0)
    unanswerable = ds.filter(lambda r: len(r["answers"]["text"]) == 0)
    n_un = int(n * unanswerable_share)
    rows = list(answerable.select(range(n - n_un))) + list(unanswerable.select(range(n_un)))
    contexts = list({r["context"] for r in islice(ds, 50_000)})
    rng = random.Random(seed)
    out = []
    for r in rows:
        passages = [r["context"], rng.choice(contexts)]
        rng.shuffle(passages)
        answer = r["answers"]["text"][0] if r["answers"]["text"] else "The context does not say."
        out.append({"messages": [{"role": "user", "content": context_prompt("\n\n".join(passages), r["question"])},
                                 {"role": "assistant", "content": answer}]})
    return Dataset.from_list(out)


def tinygsm_code(n, seed):
    """TinyGSM solutions rewritten as plain statements that set `result`, which rag/calc.py runs."""
    out = []
    # One of the 17 shards (~700k problems) is plenty and avoids streaming the whole 12M set over Wi-Fi.
    ds = load_dataset("TinyGSM/TinyGSM", data_files="data/train-00000-of-00017.parquet", split="train").shuffle(seed=seed)
    for r in ds:
        try:
            fn = ast.parse(r["code"]).body[0]
            body = [b for b in fn.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
            if not isinstance(body[-1], ast.Return):
                continue
            ret = body.pop()
            if not (isinstance(ret.value, ast.Name) and ret.value.id == "result"):
                body.append(ast.Assign(targets=[ast.Name("result", ast.Store())], value=ret.value, lineno=0))
            code = ast.unparse(ast.Module(body=body, type_ignores=[]))
            calc.check(code)
        except Exception:
            continue
        out.append({"messages": [{"role": "user", "content": r["question"].strip()},
                                 {"role": "assistant", "content": f"```python\n{code}\n```"}]})
        if len(out) >= n:
            break
    return Dataset.from_list(out)


ANNOT = re.compile(r"<<([^=>]+)=([^>]+)>>")


def gsm8k_program(answer, with_plan):
    """GSM8K train solution -> Python steps. Results of earlier steps are referenced by variable, so the model never
    has to compute a number itself. with_plan keeps each solution sentence as a comment above its step."""
    lines, names = [], {}
    for sent in answer.split("####")[0].strip().split("\n"):
        if with_plan:
            # Keep the sentence and its expression but drop computed values ("= <<12*2=24>>24"),
            # naming numbers from earlier steps by their variable.
            plan = re.sub(r"\s*=\s*\$?<<[^>]*>>\$?[\d.,]*\d", "", sent)
            plan = re.sub(r"\d+(?:\.\d+)?", lambda m: names.get(m.group(0), m.group(0)), plan).strip()
            if plan and ANNOT.search(sent):
                lines.append(f"# {plan}")
        for expr, val in ANNOT.findall(sent):
            expr = expr.replace("x", "*").replace("×", "*")
            # Replace numbers produced by earlier steps with their variable names.
            expr = re.sub(r"\d+(?:\.\d+)?", lambda m: names.get(m.group(0), m.group(0)), expr)
            var = f"step{len(names) + 1}"
            names[val.strip()] = var
            lines.append(f"{var} = {expr}")
    if not names:
        return None
    lines.append(f"result = step{len(names)}")
    return "\n".join(lines)


def gsm8k_code(with_plan, seed):
    out = []
    for r in load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed):
        code = gsm8k_program(r["answer"], with_plan)
        try:
            gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
            if code is None or abs(float(calc.run(code)) - gold) > 1e-4:
                continue
        except Exception:
            continue
        out.append({"messages": [{"role": "user", "content": r["question"].strip()},
                                 {"role": "assistant", "content": f"```python\n{code}\n```"}]})
    return Dataset.from_list(out)


REFUSAL = re.compile(r"as an ai|i don't have personal|i do not have personal|i cannot provide|i'm sorry, but i", re.I)

IDENTITY = "I'm Mishka, a small AI assistant that runs offline on a Raspberry Pi. I can chat, answer questions about facts I look up in Wikipedia, write short Python, and solve word problems with Python."
GREETINGS = [("Hi!", "Hi! How can I help you today?"), ("Hello", "Hello! What can I do for you?"), ("Hey", "Hey! What's up?"),
             ("Hi, how are you?", "I'm doing well, thanks for asking! How are you?"),
             ("How are you doing today?", "Pretty good, thank you! What would you like to talk about?"),
             ("Good morning!", "Good morning! I hope your day is off to a nice start. How can I help?"),
             ("Good night", "Good night! Sleep well."), ("Thanks!", "You're welcome!"), ("Thank you so much", "Happy to help!"),
             ("Bye", "Bye! Talk to you later."), ("What's up?", "Not much, just here and ready to help. What's on your mind?"),
             ("I'm bored", "Want me to tell you a short story or a fun fact? Or we could solve a puzzle together."),
             ("Tell me a joke", "Why did the computer go to the doctor? Because it had a virus!")]
WHO = ["What's your name?", "Who are you?", "What are you?", "What can you do?", "Introduce yourself.", "Are you a robot?"]
HELLO = [("Write me a hello world Python script.", 'print("Hello, world!")'),
         ("Write a hello world program in Python", 'print("Hello, world!")'),
         ("Print hello world in Python", 'print("Hello, world!")'),
         ("Write a Python script that greets the user by name.", 'name = input("What is your name? ")\nprint(f"Hello, {name}!")'),
         ("Write a Python function that adds two numbers.", "def add(a, b):\n    return a + b"),
         ("Write a Python function that reverses a string.", "def reverse_string(s):\n    return s[::-1]"),
         ("Write a Python function is_even(n).", "def is_even(n):\n    return n % 2 == 0"),
         ("Write a Python loop that prints the numbers 1 to 5.", "for i in range(1, 6):\n    print(i)")]


def small_talk(seed):
    conv = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft").select_columns(["messages"])
    rows = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]} for q, a in GREETINGS] * 20
    rows += [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": IDENTITY}]} for q in WHO] * 20
    rows += [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": f"```python\n{c}\n```"}]}
             for q, c in HELLO] * 20
    return concatenate_datasets([conv, conv, conv, Dataset.from_list(rows)])


def no_refusals(ds):
    return ds.filter(lambda r: not any(m["role"] == "assistant" and REFUSAL.search(m["content"]) for m in r["messages"]))


def ultrachat200k(n, seed):
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=seed).select_columns(["messages"])
    ds = no_refusals(ds.select(range(min(n * 2, len(ds)))))
    return ds.select(range(min(n, len(ds))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", choices=["chat", "grounded", "v3", "math", "chat2", "chat3", "clean", "gsm8k_code", "gsm8k_plan", "selftrain"], default="chat")
    ap.add_argument("--model", default="runs/mishka-33m-base/final")
    ap.add_argument("--out", default="runs/mishka-33m")
    ap.add_argument("--ultrachat", type=int, default=200_000)
    ap.add_argument("--openhermes", type=int, default=300_000)
    ap.add_argument("--tinystories", type=int, default=50_000)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--data", default=None, help="--mix selftrain: jsonl from scripts/sample_verify.py")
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

    if args.mix == "chat":
        parts = [ultrachat(args.ultrachat, args.seed), openhermes(args.openhermes, args.seed), tinystories(args.tinystories, args.seed)]
    elif args.mix == "v3":
        parts = [squad_multi(30_000, 0.1, args.seed), rag12k(args.seed), dolly(args.seed), tinygsm_code(40_000, args.seed),
                 python_instructions(args.seed), ultrachat(20_000, args.seed + 1), openhermes(20_000, args.seed + 1)]
    elif args.mix == "chat2":
        parts = [small_talk(args.seed), ultrachat200k(30_000, args.seed), no_refusals(openhermes(20_000, args.seed + 4)),
                 python_instructions(args.seed), tinygsm_code(15_000, args.seed + 1), gsm8k_code(False, args.seed)]
    elif args.mix == "clean":
        parts = [small_talk(args.seed), ultrachat200k(150_000, args.seed), no_refusals(openhermes(200_000, args.seed)),
                 python_instructions(args.seed), tinystories(30_000, args.seed)]
    elif args.mix == "chat3":
        parts = [small_talk(args.seed), ultrachat200k(10_000, args.seed), python_instructions(args.seed).select(range(5_000)),
                 tinygsm_code(5_000, args.seed + 2), gsm8k_code(False, args.seed)]
    elif args.mix == "math":
        # No grounding data: plain mishka-135m already uses RAG context best (eval/results.md).
        parts = [tinygsm_code(40_000, args.seed), gsm8k_code(False, args.seed),
                 ultrachat(20_000, args.seed + 1), openhermes(20_000, args.seed + 1)]
    elif args.mix in ("gsm8k_code", "gsm8k_plan"):
        # A/B on the same problems: code only vs. a short plan comment before each step.
        parts = [gsm8k_code(args.mix == "gsm8k_plan", args.seed), ultrachat(1_000, args.seed + 2)]
    elif args.mix == "selftrain":
        verified = Dataset.from_json(args.data)
        n = max(1, len(verified) // 2)
        parts = [verified, ultrachat(n, args.seed + 3), openhermes(n, args.seed + 3)]
    else:
        # Different seed than round 1 so the replay is mostly unseen conversations.
        parts = [squad(30_000, args.seed), rag12k(args.seed), dolly(args.seed), python_instructions(args.seed),
                 ultrachat(10_000, args.seed + 1), openhermes(10_000, args.seed + 1)]
    data = concatenate_datasets(parts).shuffle(seed=args.seed)
    data = data.train_test_split(test_size=min(1000, len(data) // 10), seed=args.seed)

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
