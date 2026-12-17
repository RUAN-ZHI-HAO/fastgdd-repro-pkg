#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python3}"
"$PYTHON_BIN" -m venv .venv-cu128
p="$ROOT/.venv-cu128/bin/python"

pip_args=(--disable-pip-version-check --no-cache-dir --retries 2 --timeout 40 -c env/constraints-cu128.txt)
"$p" -m pip install "${pip_args[@]}" --index-url https://download.pytorch.org/whl/cu128 "torch==2.7.1+cu128" "torchvision==0.22.1+cu128"
"$p" -m pip install "${pip_args[@]}" --only-binary=:all: --no-index -f https://data.pyg.org/whl/torch-2.7.0+cu128.html 'torch-scatter==2.1.2+pt27cu128' 'torch-sparse==0.6.18+pt27cu128' --no-deps
"$p" -m pip install "${pip_args[@]}" -r env/requirements-cu128.lock
"$p" -m pip check

"$p" -c 'import torch, torch_scatter, torch_sparse; assert torch.cuda.is_available(); print("ENV_OK", torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
