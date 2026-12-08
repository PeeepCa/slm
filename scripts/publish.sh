#!/usr/bin/env bash
# Publish a finished model: scripts/publish.sh <run dir with weights> <name>
# Copies weights to models/<name> (README.md there is kept), writes F16 + Q8_0 GGUF to gguf/, uploads all to HF PeeepCa/<name> (private).
set -euo pipefail
cd "$(dirname "$0")/.."
src=$1; name=$2
LLAMA_CPP=${LLAMA_CPP:-$HOME/dev/llama.cpp}
# Uploads over Wi-Fi drop now and then: retry, falling back to plain HTTP instead of Xet.
retry() {
  for i in 1 2 3 4 5 6; do
    "$@" && return 0
    echo "attempt $i failed: $*" >&2
    export HF_HUB_DISABLE_XET=1
    sleep $((i * 60))
  done
  return 1
}
mkdir -p "models/$name" gguf
cp "$src"/{config.json,generation_config.json,model.safetensors,tokenizer_config.json,tokenizer.json} "models/$name/"
[ -f "$src/chat_template.jinja" ] && cp "$src/chat_template.jinja" "models/$name/"
for t in f16 q8_0; do
  .venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" "models/$name" --outtype $t --outfile "gguf/$name-$t.gguf"
done
retry .venv/bin/python -c "from huggingface_hub import create_repo; create_repo(\"PeeepCa/$name\", private=True, exist_ok=True)"
retry .venv/bin/hf upload "PeeepCa/$name" "models/$name" . --commit-message "Upload $name"
for t in f16 q8_0; do
  retry .venv/bin/hf upload "PeeepCa/$name" "gguf/$name-$t.gguf" "$name-$t.gguf" --commit-message "Add $t GGUF"
done
