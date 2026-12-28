# slm
Small language models

**Mishka** (mishka-33m, then mishka-135m): tiny models pretrained from scratch on a Jetson AGX Orin 64 GB (JetPack 7, CUDA 13), aimed at running on a Raspberry Pi Zero 2 W.

## Models (Hugging Face, private for now)

| Model | What it is |
| --- | --- |
| [PeeepCa/mishka-33m-base](https://huggingface.co/PeeepCa/mishka-33m-base) | 31.5M base, 2B curated tokens |
| [PeeepCa/mishka-33m](https://huggingface.co/PeeepCa/mishka-33m) | 33M chat (UltraChat + OpenHermes + TinyStories) |
| [PeeepCa/mishka-135m-base](https://huggingface.co/PeeepCa/mishka-135m-base) | 134.5M base, same data |
| [PeeepCa/mishka-135m](https://huggingface.co/PeeepCa/mishka-135m) | 135M chat |
| [PeeepCa/mishka-135m-grounded](https://huggingface.co/PeeepCa/mishka-135m-grounded) | 135M chat + round 2 SFT: answer-from-context, short Python |
| [PeeepCa/mishka-135m-v2](https://huggingface.co/PeeepCa/mishka-135m-v2) | grounded + DPO on UltraFeedback |
| [PeeepCa/mishka-135m-v3](https://huggingface.co/PeeepCa/mishka-135m-v3) | multi-passage grounding + math as Python + DPO |
| [PeeepCa/mishka-135m-chat2](https://huggingface.co/PeeepCa/mishka-135m-chat2) | small-talk patch, too weak; not recommended |
| [PeeepCa/mishka-135m-chat3](https://huggingface.co/PeeepCa/mishka-135m-chat3) | mishka-135m-math + stronger small-talk patch; no "as an AI" replies, RAG facts 7/8, GSM8K 8.5% |
| [PeeepCa/mishka-135m-base-6b](https://huggingface.co/PeeepCa/mishka-135m-base-6b) | 135M base continued to 6B curated tokens (val loss 2.04) |
| [PeeepCa/mishka-135m-6b](https://huggingface.co/PeeepCa/mishka-135m-6b) | clean chat SFT from the 6B base |
| **[PeeepCa/mishka-135m-6b-math](https://huggingface.co/PeeepCa/mishka-135m-6b-math)** | **recommended for the Pi:** 6B chat + math as Python + small talk; Q8_0: GSM8K 19/200, RAG 51/100 (eval/results_6b.md) |
| [PeeepCa/mishka-135m-math](https://huggingface.co/PeeepCa/mishka-135m-math)** | 135M chat + math as Python; RAG facts 7/8, GSM8K 10% (run code with `rag/calc.py`) |

Each repo has the HF weights plus F16 and Q8_0 GGUF files. Weights are not kept in this git repo; `scripts/publish.sh` uploads them.

## Pipeline

```bash
./scripts/setup_env.sh                                              # .venv with CUDA PyTorch + HF stack
./scripts/launch.sh prepdata scripts/prepare_pretrain_data.py       # FineWeb-Edu + Cosmopedia -> data/pretrain/*.bin (2B tokens)
./scripts/launch.sh pretrain33m scripts/pretrain.py                 # 33M from scratch (can start while prepdata runs)
./scripts/launch.sh pretrain135m scripts/pretrain.py --size 135m    # next: SmolLM2-135M shape
./scripts/pretrain_360m.sh                                        # 360M (SmolLM2-360M shape) on 6B tokens, Liger kernels, ~10 days
./scripts/launch.sh sft33m scripts/sft_chat.py                      # chat SFT: UltraChat + OpenHermes-2.5 + TinyStories
scripts/followup_135m.sh                                           # publish 135M base/chat, round 2 grounded SFT, DPO; publishes each
```

`scripts/train_lora.py` / `prepare_data.py` are a separate LoRA SFT of Qwen2.5-Coder for Python.

## Self-improvement loop (expert iteration)

```bash
scripts/expert_iter.sh                                   # from runs/mishka-135m-math/final, up to 3 rounds; rerun resumes
FIELD=data/field_log.jsonl ROUNDS=5 scripts/expert_iter.sh  # also learn from math questions logged on the Pi
```

Each round samples 8 programs per GSM8K *train* problem, keeps one that `rag/calc.py` verifies (`scripts/sample_verify.py`), fine-tunes the start model on them, and gates the Q8_0 GGUF through llama-server on GSM8K test + 100 RAG questions (`eval/gate_eval.py`, `eval/rag_questions.jsonl`). A round is kept only if GSM8K improves and RAG stays within 2 of the start; the best model is published as `mishka-135m-ei`. Results: `eval/results_ei.md`.

## Monitoring

```bash
tail -f logs/pretrain33m_latest.log
.venv/bin/tensorboard --logdir runs --bind_all     # http://<orin>:6006
kill $(cat logs/pretrain33m.pid)                   # stop; relaunching resumes from the last checkpoint
```

## Offline Wikipedia RAG (for the Pi)

```bash
.venv/bin/python rag/build_index.py                        # Simple English Wikipedia -> rag/wiki_simple.db (0.5 GB, ~370k chunks, SQLite FTS5)
llama-server -m mishka-135m-grounded-q8_0.gguf -c 2048 -t 4 --port 8080
python3 rag/ask.py "What is the capital of France?" --show-context   # stdlib only; --no-rag to compare
```

Full English Wikipedia: `--wiki 20231101.en` (much larger; plan for a 64 GB card).

Math on the Pi: `python3 rag/ask.py "..." --no-rag --samples 4 --log field_log.jsonl` runs 4 programs, answers with the majority, and logs the question and results; copy the log to the Orin and pass it as `FIELD=` to the loop.
