#!/usr/bin/env bash
# mishka-135m-v3: round 2 redo (multi-passage grounding, math as Python), an A/B on plan comments, DPO, eval, publish.
set -uo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
ts() { date +%Y%m%d_%H%M%S; }
run() { [ -f "$2/final/model.safetensors" ] || python -u "${@:3}" --out "$2" > "logs/$1_$(ts).log" 2>&1 || exit 1; }

run v3sft runs/mishka-135m-v3-sft scripts/sft_chat.py --mix v3 --model runs/mishka-135m/final \
  --epochs 2 --lr 2e-4 --batch-size 8 --grad-accum 8
# A/B: identical GSM8K problems, code only vs. a plan comment before each step.
for mix in gsm8k_code gsm8k_plan; do
  run "ab_$mix" "runs/ab-$mix" scripts/sft_chat.py --mix $mix --model runs/mishka-135m-v3-sft/final \
    --epochs 1 --lr 5e-5 --batch-size 8 --grad-accum 8
done
python -u eval/gsm8k_eval.py runs/mishka-135m-v3-sft/final runs/ab-gsm8k_code/final runs/ab-gsm8k_plan/final -n 200 \
  > logs/gsm8k_ab_$(ts).log 2>&1
run dpov3 runs/mishka-135m-v3 scripts/dpo.py --model runs/mishka-135m-v3-sft/final --lr 5e-6
python -u eval/gsm8k_eval.py runs/mishka-135m/final runs/mishka-135m-v3/final -n 200 > logs/gsm8k_v3_$(ts).log 2>&1
python -u eval/run_eval.py > logs/eval_v3_$(ts).log 2>&1
./scripts/publish.sh runs/mishka-135m-v3/final mishka-135m-v3 > logs/publish_mishka-135m-v3.log 2>&1
