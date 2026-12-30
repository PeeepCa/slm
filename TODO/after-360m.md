# Plan: after the 360M pretraining

**Status:** planned (Josef, 2026-12-30). Do not start any GPU job on the Orin while `pretrain360m` runs
(`logs/pretrain360m_latest.log`, ETA ~2027-01-10). CPU-only prep (data, scripts) is fine.

## 1. Chat + math fine-tune (as for 135M)
- Base: `runs/mishka-360m-base/final`. Same two rounds as `scripts/after_6b.sh`: `--mix clean` chat SFT, then `--mix chat2` math-as-code.
- Add `--liger` to `sft_chat.py` (about 2x faster steps in pretraining).
- Gate: Q8_0 GGUF, 200 GSM8K + 100 RAG questions, compared with mishka-135m-6b-math (19/51).

## 2. Short step-by-step reasoning trial
- Small models can't do long "thinking" chains, so test a short one: 2-5 numbered steps, then the answer
  (or the Python program for word problems).
- Data: GSM8K/TinyGSM solutions rewritten as short plans, plus verified self-generated traces (`scripts/sample_verify.py`).
- Run it as an A/B against the math-as-code model on the same gate. Earlier 135M test of plan comments gave no gain,
  so keep it only if GSM8K improves at equal RAG score.

## 3. Tiny LoRA add-on trained from logged outcomes ("self-changing weights")
- On the Pi, `rag/ask.py` logs prompts, answers and an outcome signal (verified math result, user thumbs up/down).
- Periodically copy the log to the Orin, train a rank-4-8 LoRA on the good outcomes (`scripts/train_lora.py`),
  and ship it as a separate GGUF LoRA adapter that llama.cpp loads on top of the base model, so it can be dropped or rolled back.
- Ship only if the adapter passes the same gate (no RAG/GSM8K regression).

## 4. Ornith ideas
- Pick training tasks that are hard but solvable: sample k answers per problem and keep the problems the model solves
  sometimes (for example 1-6 of 8), dropping ones it always or never solves. Use this when building the data for steps 2 and 3.
- Look at other ideas from Ornith as they come up and add them here.
