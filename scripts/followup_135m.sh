#!/usr/bin/env bash
# After queue_after_135m.sh: publish each 135M model as it lands, then run round 2 (grounded SFT) and round 3 (DPO), publishing both.
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
until [ -f runs/mishka-135m-base/final/model.safetensors ]; do sleep 300; done
sleep 120
./scripts/publish.sh runs/mishka-135m-base/final mishka-135m-base
while kill -0 "$(cat logs/queue.pid)" 2>/dev/null; do sleep 300; done
./scripts/publish.sh runs/mishka-135m/final mishka-135m
python -u scripts/sft_chat.py --mix grounded --model runs/mishka-135m/final --out runs/mishka-135m-grounded \
  --epochs 2 --lr 2e-4 --batch-size 8 --grad-accum 8 > logs/sft135m_grounded_$(date +%Y%m%d_%H%M%S).log 2>&1
./scripts/publish.sh runs/mishka-135m-grounded/final mishka-135m-grounded
python -u scripts/dpo.py --model runs/mishka-135m-grounded/final --out runs/mishka-135m-v2 > logs/dpo135m_$(date +%Y%m%d_%H%M%S).log 2>&1
./scripts/publish.sh runs/mishka-135m-v2/final mishka-135m-v2
