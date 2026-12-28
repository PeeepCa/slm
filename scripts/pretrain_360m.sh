#!/usr/bin/env bash
# 360M (SmolLM2-360M shape) from scratch on the 6B curated tokens: data/pretrain (2B) then data/pretrain2 (4B).
# Liger kernels (fused linear+cross-entropy) halve the step time on the Orin at 50W; torch.compile did not help.
# 262k tokens/step, 22.9k steps, ~37 s/step at 50W: about 10 days. Relaunching resumes from the last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/launch.sh pretrain360m scripts/pretrain.py --size 360m --data data/pretrain data/pretrain2 \
  --tokens 6e9 --lr 2e-3 --batch-size 8 --grad-accum 16 --liger --out runs/mishka-360m-base
