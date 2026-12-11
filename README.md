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
| **[PeeepCa/mishka-135m-math](https://huggingface.co/PeeepCa/mishka-135m-math)** | **recommended for the Pi:** 135M chat + math as Python; RAG facts 7/8, GSM8K 10% (run code with `rag/calc.py`) |

Each repo has the HF weights plus F16 and Q8_0 GGUF files. Weights are not kept in this git repo; `scripts/publish.sh` uploads them.

## Pipeline

```bash
./scripts/setup_env.sh                                              # .venv with CUDA PyTorch + HF stack
./scripts/launch.sh prepdata scripts/prepare_pretrain_data.py       # FineWeb-Edu + Cosmopedia -> data/pretrain/*.bin (2B tokens)
./scripts/launch.sh pretrain33m scripts/pretrain.py                 # 33M from scratch (can start while prepdata runs)
./scripts/launch.sh pretrain135m scripts/pretrain.py --size 135m    # next: SmolLM2-135M shape
./scripts/launch.sh sft33m scripts/sft_chat.py                      # chat SFT: UltraChat + OpenHermes-2.5 + TinyStories
scripts/followup_135m.sh                                           # publish 135M base/chat, round 2 grounded SFT, DPO; publishes each
```

`scripts/train_lora.py` / `prepare_data.py` are a separate LoRA SFT of Qwen2.5-Coder for Python.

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
