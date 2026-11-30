#!/usr/bin/env bash
# Run a training script detached: scripts/launch.sh <name> <script.py> [args...]. Logs to logs/<name>_*.log.
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; shift
mkdir -p logs
. .venv/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log=logs/${name}_$(date +%Y%m%d_%H%M%S).log
nohup python -u "$@" > "$log" 2>&1 &
echo $! > logs/$name.pid
ln -sf "$(basename "$log")" logs/${name}_latest.log
echo "started $name pid $(cat logs/$name.pid), log $log"
