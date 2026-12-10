#!/usr/bin/env bash
# mishka-135m-math: mishka-135m chat + math-as-Python only (keeps its RAG behaviour), then eval and publish.
set -uo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
ts() { date +%Y%m%d_%H%M%S; }
[ -f runs/mishka-135m-math/final/model.safetensors ] || python -u scripts/sft_chat.py --mix math --model runs/mishka-135m/final \
  --out runs/mishka-135m-math --epochs 2 --lr 2e-4 --batch-size 8 --grad-accum 8 > logs/mathsft_$(ts).log 2>&1 || exit 1
python -u eval/gsm8k_eval.py runs/mishka-135m-math/final -n 200 > logs/gsm8k_math_$(ts).log 2>&1
python -u eval/run_eval.py > logs/eval_math_$(ts).log 2>&1
./scripts/publish.sh runs/mishka-135m-math/final mishka-135m-math > logs/publish_mishka-135m-math.log 2>&1
