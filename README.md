# slm
Small language models

**Mishka** (mishka-33m, then mishka-135m): tiny models pretrained from scratch on a Jetson AGX Orin 64 GB (JetPack 7, CUDA 13), aimed at running on a Raspberry Pi Zero 2 W.

## Pipeline

```bash
./scripts/setup_env.sh                                              # .venv with CUDA PyTorch + HF stack
./scripts/launch.sh prepdata scripts/prepare_pretrain_data.py       # FineWeb-Edu + Cosmopedia -> data/pretrain/*.bin (2B tokens)
./scripts/launch.sh pretrain33m scripts/pretrain.py                 # 33M from scratch (can start while prepdata runs)
./scripts/launch.sh pretrain135m scripts/pretrain.py --size 135m    # next: SmolLM2-135M shape
./scripts/launch.sh sft33m scripts/sft_chat.py                      # chat SFT: UltraChat + OpenHermes-2.5 + TinyStories
```

`scripts/train_lora.py` / `prepare_data.py` are a separate LoRA SFT of Qwen2.5-Coder for Python.

## Monitoring

```bash
tail -f logs/pretrain33m_latest.log
.venv/bin/tensorboard --logdir runs --bind_all     # http://<orin>:6006
kill $(cat logs/pretrain33m.pid)                   # stop; relaunching resumes from the last checkpoint
```
