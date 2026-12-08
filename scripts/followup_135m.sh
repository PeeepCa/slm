#!/usr/bin/env bash
# After the 135M chat SFT: round 2 (grounded SFT) and round 3 (DPO). Each finished model is published in the
# background so an upload problem never holds up the GPU. Steps whose output already exists are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
publish() { [ -f "logs/published_$2" ] || { ./scripts/publish.sh "$1" "$2" > "logs/publish_$2.log" 2>&1 && touch "logs/published_$2"; } & }
publish runs/mishka-135m/final mishka-135m
[ -f runs/mishka-135m-grounded/final/model.safetensors ] || python -u scripts/sft_chat.py --mix grounded \
  --model runs/mishka-135m/final --out runs/mishka-135m-grounded --epochs 2 --lr 2e-4 --batch-size 8 --grad-accum 8 \
  > logs/sft135m_grounded_$(date +%Y%m%d_%H%M%S).log 2>&1 || exit 1
publish runs/mishka-135m-grounded/final mishka-135m-grounded
[ -f runs/mishka-135m-v2/final/model.safetensors ] || python -u scripts/dpo.py --model runs/mishka-135m-grounded/final \
  --out runs/mishka-135m-v2 > logs/dpo135m_$(date +%Y%m%d_%H%M%S).log 2>&1 || exit 1
publish runs/mishka-135m-v2/final mishka-135m-v2
wait
