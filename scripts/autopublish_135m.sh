#!/usr/bin/env bash
# Publishes mishka-135m-base and mishka-135m (GitHub + HF + GGUF) as soon as each training run finishes.
set -euo pipefail
cd "$(dirname "$0")/.."
push() { git add "models/$1" && git commit -qm "Add $1" && git push -q || true; }
until [ -f runs/mishka-135m-base/final/model.safetensors ]; do sleep 300; done
sleep 120
./scripts/publish.sh runs/mishka-135m-base/final mishka-135m-base
push mishka-135m-base
until [ -f runs/mishka-135m/final/chat_template.jinja ]; do sleep 300; done
sleep 120
./scripts/publish.sh runs/mishka-135m/final mishka-135m
push mishka-135m
