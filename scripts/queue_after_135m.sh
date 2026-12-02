#!/usr/bin/env bash
# Pauses 135M pretraining at its next checkpoint so the 33M chat SFT runs alone, then resumes 135M and runs its chat SFT.
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
# Launched before the rename to mishka.
old=runs/misha-135m-base
until [ -d $old/checkpoint-1500 ] && [ -f $old/checkpoint-1500/trainer_state.json ]; do sleep 30; done
sleep 60
kill "$(cat logs/pretrain135m.pid)"
while kill -0 "$(cat logs/pretrain135m.pid)" 2>/dev/null; do sleep 10; done
mv $old runs/mishka-135m-base
while kill -0 "$(cat logs/sft33m.pid)" 2>/dev/null; do sleep 60; done
./scripts/launch.sh pretrain135m scripts/pretrain.py --size 135m --batch-size 8 --grad-accum 16
sleep 30
while kill -0 "$(cat logs/pretrain135m.pid)" 2>/dev/null; do sleep 60; done
python -u scripts/sft_chat.py --model runs/mishka-135m-base/final --out runs/mishka-135m --batch-size 8 --grad-accum 8 > logs/sft135m_$(date +%Y%m%d_%H%M%S).log 2>&1
