#!/usr/bin/env bash
# Waits for the running 135M pretrain, then runs chat SFT for 33M (unless already done) and 135M in sequence.
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
while kill -0 "$(cat logs/pretrain135m.pid)" 2>/dev/null; do sleep 60; done
# Launched before the rename to mishka.
[ -d runs/misha-135m-base ] && mv runs/misha-135m-base runs/mishka-135m-base
[ -d runs/mishka-33m/final ] || python -u scripts/sft_chat.py --model runs/mishka-33m-base/final --out runs/mishka-33m > logs/sft33m_$(date +%Y%m%d_%H%M%S).log 2>&1
python -u scripts/sft_chat.py --model runs/mishka-135m-base/final --out runs/mishka-135m --batch-size 8 --grad-accum 8 > logs/sft135m_$(date +%Y%m%d_%H%M%S).log 2>&1
