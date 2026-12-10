#!/usr/bin/env bash
# Expert iteration (SEAL's outer loop with a hard verifier), unattended on the Orin.
# Each round: sample programs for GSM8K train from the best model so far, keep the ones rag/calc.py verifies
# (scripts/sample_verify.py), SFT the start model on them (ReST-EM: always from START, so rounds don't drift),
# convert to Q8_0 GGUF, and gate it through llama-server on GSM8K test + 100 RAG questions (eval/gate_eval.py).
# A round becomes the new best only if GSM8K goes up and RAG stays within RAG_TOL of the start model.
# Stops after ROUNDS rounds or PATIENCE rounds without a new best, then publishes the best model.
#
#   scripts/expert_iter.sh                         # defaults below; rerun to resume
#   FIELD=data/field_log.jsonl ROUNDS=5 scripts/expert_iter.sh
set -uo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
START=${START:-runs/mishka-135m-math/final}
NAME=${NAME:-mishka-135m-ei}
OUT=${OUT:-runs/ei}
ROUNDS=${ROUNDS:-3}
PATIENCE=${PATIENCE:-2}
K=${K:-8}
RAG_TOL=${RAG_TOL:-2}
GSM_N=${GSM_N:-200}
FIELD=${FIELD:-}
PORT=${PORT:-8090}
LLAMA_CPP=${LLAMA_CPP:-$HOME/dev/llama.cpp}
LLAMA_SERVER=${LLAMA_SERVER:-$LLAMA_CPP/build/bin/llama-server}
ts() { date +%Y%m%d_%H%M%S; }
mkdir -p "$OUT" logs

# gate <hf model dir> <dir for gguf + gate.json>: prints "gsm8k rag"; cached in gate.json.
gate() {
  local model=$1 dir=$2
  if [ ! -f "$dir/gate.json" ]; then
    mkdir -p "$dir"
    [ -f "$dir/model-q8_0.gguf" ] || python "$LLAMA_CPP/convert_hf_to_gguf.py" "$model" --outtype q8_0 \
      --outfile "$dir/model-q8_0.gguf" > "logs/ei_gguf_$(ts).log" 2>&1 || return 1
    "$LLAMA_SERVER" -m "$dir/model-q8_0.gguf" -c 2048 -ngl 99 --port "$PORT" > "logs/ei_server_$(ts).log" 2>&1 &
    local pid=$!
    for _ in $(seq 120); do curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break; sleep 1; done
    python -u eval/gate_eval.py --server "http://127.0.0.1:$PORT" -n "$GSM_N" > "$dir/gate.json.tmp" 2> "logs/ei_gate_$(ts).log"
    local rc=$?
    kill "$pid"; wait "$pid" 2> /dev/null
    [ $rc -eq 0 ] || return 1
    tail -n 1 "$dir/gate.json.tmp" > "$dir/gate.json" && rm "$dir/gate.json.tmp"
  fi
  python -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['gsm8k'], r['rag'])" "$dir/gate.json"
}

read -r BASE_GSM BASE_RAG < <(gate "$START" "$OUT/round0") || { echo "baseline gate failed" >&2; exit 1; }
BEST=$START; BEST_GSM=$BASE_GSM; misses=0
printf "round\tgsm8k/%s\trag/100\texamples\tresult\n0\t%s\t%s\t-\tstart (%s)\n" "$GSM_N" "$BASE_GSM" "$BASE_RAG" "$START" > "$OUT/gate.tsv"

for r in $(seq 1 "$ROUNDS"); do
  dir=$OUT/round$r
  mkdir -p "$dir"
  [ -f "$dir/data.jsonl" ] || python -u scripts/sample_verify.py "$BEST" --out "$dir/data.jsonl" -k "$K" --seed "$r" \
    ${FIELD:+--field "$FIELD"} > "logs/ei_sample${r}_$(ts).log" 2>&1 || exit 1
  [ -f "$dir/final/model.safetensors" ] || python -u scripts/sft_chat.py --mix selftrain --data "$dir/data.jsonl" \
    --model "$START" --out "$dir" --epochs 2 --lr 5e-5 --batch-size 8 --grad-accum 8 > "logs/ei_sft${r}_$(ts).log" 2>&1 || exit 1
  read -r gsm rag < <(gate "$dir/final" "$dir") || { echo "gate failed in round $r" >&2; exit 1; }
  n=$(wc -l < "$dir/data.jsonl")
  if [ "$gsm" -gt "$BEST_GSM" ] && [ "$rag" -ge $((BASE_RAG - RAG_TOL)) ]; then
    BEST=$dir/final; BEST_GSM=$gsm; misses=0; result="new best"
  else
    misses=$((misses + 1)); result=rejected
  fi
  printf "%s\t%s\t%s\t%s\t%s\n" "$r" "$gsm" "$rag" "$n" "$result" >> "$OUT/gate.tsv"
  [ "$misses" -ge "$PATIENCE" ] && break
done

{ echo "# Expert iteration ($NAME)"; echo
  echo "Gate = Q8_0 GGUF via llama-server, greedy. GSM8K test first $GSM_N; RAG = eval/rag_questions.jsonl with Simple Wikipedia top-2."
  echo "Accepted if GSM8K beats the best so far and RAG >= start - $RAG_TOL. Best: \`$BEST\`."; echo
  head -n 1 "$OUT/gate.tsv" | sed 's/\t/ | /g; s/^/| /; s/$/ |/'
  head -n 1 "$OUT/gate.tsv" | awk -F'\t' '{s="|"; for(i=1;i<=NF;i++) s=s" --- |"; print s}'
  tail -n +2 "$OUT/gate.tsv" | sed 's/\t/ | /g; s/^/| /; s/$/ |/'
} > eval/results_ei.md
cat "$OUT/gate.tsv"

[ "$BEST" != "$START" ] && ./scripts/publish.sh "$BEST" "$NAME" > "logs/publish_$NAME.log" 2>&1
exit 0
