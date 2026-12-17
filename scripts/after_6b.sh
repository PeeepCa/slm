#!/usr/bin/env bash
# After the 6B-token pretrain: clean chat SFT from the base, then the math round, eval against chat3, publish each.
set -uo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
ts() { date +%Y%m%d_%H%M%S; }
while kill -0 "$(cat logs/pretrain135m6b.pid)" 2>/dev/null; do sleep 300; done
[ -f runs/mishka-135m-base-6b/final/model.safetensors ] || exit 1
./scripts/publish.sh runs/mishka-135m-base-6b/final mishka-135m-base-6b > logs/publish_mishka-135m-base-6b.log 2>&1 &
[ -f runs/mishka-135m-6b/final/model.safetensors ] || python -u scripts/sft_chat.py --mix clean --model runs/mishka-135m-base-6b/final \
  --out runs/mishka-135m-6b --epochs 2 --lr 5e-4 --batch-size 8 --grad-accum 8 > logs/sft6b_$(ts).log 2>&1 || exit 1
./scripts/publish.sh runs/mishka-135m-6b/final mishka-135m-6b > logs/publish_mishka-135m-6b.log 2>&1 &
[ -f runs/mishka-135m-6b-math/final/model.safetensors ] || python -u scripts/sft_chat.py --mix chat2 --model runs/mishka-135m-6b/final \
  --out runs/mishka-135m-6b-math --epochs 2 --lr 2e-4 --batch-size 8 --grad-accum 8 > logs/math6b_$(ts).log 2>&1 || exit 1
sed -i 's/^MODELS = \[.*\]/MODELS = ["mishka-135m-chat3", "mishka-135m-6b", "mishka-135m-6b-math"]/' eval/run_eval.py
python -u eval/run_eval.py > logs/eval_6b_$(ts).log 2>&1
python -u eval/gsm8k_eval.py runs/mishka-135m-6b/final runs/mishka-135m-6b-math/final -n 200 > logs/gsm8k_6b_$(ts).log 2>&1
./scripts/publish.sh runs/mishka-135m-6b-math/final mishka-135m-6b-math > logs/publish_mishka-135m-6b-math.log 2>&1
wait
