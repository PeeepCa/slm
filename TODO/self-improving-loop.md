# Queued: self-improving loop (expert iteration)

**Status:** queued. Do not start on the Orin while a training run is active; start after the mishka-135m-math pipeline
(`scripts/math_pipeline.sh`) has finished, evaluated and published.

**Source:** branch `claude/project-thread-sttoic` (PR 1), commit 72adf73:
- `scripts/expert_iter.sh`: sample -> verify -> fine-tune loop
- `scripts/sample_verify.py`: sample several answers per problem, keep only verified ones
- `eval/gate_eval.py` + `eval/rag_questions.jsonl`: 100-question RAG eval; a new model ships only if its Q8_0 GGUF passes the gate
- `rag/ask.py`: best-of-n and a field log on the Pi

**Before running:**
1. Rebase the branch on current `main`. It edits `scripts/sft_chat.py` and `rag/ask.py`, which changed since (math-as-code mix, `rag/calc.py` sandbox, lead-paragraph search).
2. Start the loop from the model that wins the mishka-135m-math eval (`eval/results.md`, `logs/gsm8k_math_*.log`).
3. Reuse `rag/calc.py` as the verifier for word problems (GSM8K / TinyGSM answers are checkable).
