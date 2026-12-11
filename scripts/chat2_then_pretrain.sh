#!/usr/bin/env bash
# chat2 patch on mishka-135m-math (publish in background), then continue 135M pretraining to 6B tokens.
set -uo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
ts() { date +%Y%m%d_%H%M%S; }
[ -f runs/mishka-135m-chat2/final/model.safetensors ] || python -u scripts/sft_chat.py --mix chat2 --model runs/mishka-135m-math/final \
  --out runs/mishka-135m-chat2 --epochs 1 --lr 1e-4 --batch-size 8 --grad-accum 8 > logs/chat2_$(ts).log 2>&1 || exit 1
./scripts/publish.sh runs/mishka-135m-chat2/final mishka-135m-chat2 > logs/publish_mishka-135m-chat2.log 2>&1 &
./scripts/launch.sh pretrain135m6b scripts/pretrain.py --size 135m --init-from runs/mishka-135m-base/final \
  --data data/pretrain2 --tokens 4e9 --lr 1.5e-3 --batch-size 8 --grad-accum 16 --out runs/mishka-135m-base-6b
wait
