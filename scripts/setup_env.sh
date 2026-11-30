#!/usr/bin/env bash
# Create .venv with Jetson CUDA 13 PyTorch + HF training stack (JetPack 7 / L4T R39, Python 3.12).
set -euo pipefail
cd "$(dirname "$0")/.."
JETSON_INDEX=${JETSON_INDEX:-https://pypi.jetson-ai-lab.io/sbsa/cu130}
if [ ! -x .venv/bin/pip ]; then
  # Ubuntu without python3-venv has no ensurepip: bootstrap pip from its PyPI wheel.
  python3 -m venv --without-pip .venv
  tmp=$(mktemp -d)
  url=$(curl -s https://pypi.org/pypi/pip/json | python3 -c "import json,sys;print([u['url'] for u in json.load(sys.stdin)['urls'] if u['filename'].endswith('.whl')][0])")
  curl -sLo "$tmp/pip.whl" "$url"
  .venv/bin/python "$tmp/pip.whl/pip" install --ignore-installed pip
  rm -rf "$tmp"
fi
. .venv/bin/activate
pip install -U pip wheel
pip install --index-url "$JETSON_INDEX/+simple" --extra-index-url https://pypi.org/simple torch
pip install -r requirements.txt
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16); print("bf16 matmul ok", (x @ x).sum().item() is not None)
PY
