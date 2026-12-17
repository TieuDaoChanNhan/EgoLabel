#!/usr/bin/env bash
# Build the two Python environments (paths from common.sh / local.env; default: this folder).
#   .venv      lerobot-annotate, Flora, scoring (env/egoext.freeze.txt)   ~7.5 GB
#   .venv-srv  vLLM 0.33 (env/vllm.freeze.txt, CUDA 13 libraries: GPU driver >= 580)   ~10 GB
# Needs Python 3.12; if there is none, uv and a Python 3.12 are downloaded next to the envs
# (no admin rights, shell files untouched). Safe to rerun.
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"
MAIN=$(dirname "$(dirname "$PY")")
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$EXT/pip-cache}   # off $HOME; delete after setup

py312() {
  if command -v python3.12 > /dev/null && python3.12 -c 'import ensurepip' 2> /dev/null; then command -v python3.12; return; fi
  local t; t=$(dirname "$MAIN")/.tools
  [ -x "$t/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$t" sh > /dev/null 2>&1
  UV_PYTHON_INSTALL_DIR=$t/python "$t/uv" python install 3.12 > /dev/null 2>&1
  ls -d "$t"/python/cpython-3.12*/bin/python3.12 | head -1
}
PYBIN=${PYBIN:-$(py312)}
echo "SETUP|python $("$PYBIN" --version 2>&1 | cut -d' ' -f2) at $PYBIN"

[ -x "$MAIN/bin/python" ] || "$PYBIN" -m venv "$MAIN"
"$MAIN/bin/pip" install -q -U pip
"$MAIN/bin/pip" install -q -r "$OUT_DIR/env/egoext.freeze.txt" --extra-index-url https://download.pytorch.org/whl/cu128
[ -x "$VLLM_ENV/bin/python" ] || "$PYBIN" -m venv "$VLLM_ENV"
"$VLLM_ENV/bin/pip" install -q -U pip
"$VLLM_ENV/bin/pip" install -q -r "$OUT_DIR/env/vllm.freeze.txt"

# FlashInfer's on-the-fly kernel build links -lcudart from $CUDA_HOME/lib64; the pip toolkit ships
# only lib/libcudart.so.13 (needed on a B200 node).
cu=$VLLM_ENV/lib/python3.12/site-packages/nvidia/cu13
[ -f "$cu/lib/libcudart.so.13" ] && mkdir -p "$cu/lib64" && ln -sfn ../lib/libcudart.so.13 "$cu/lib64/libcudart.so"

"$MAIN/bin/python" -c "import torch, lerobot; print('SETUP|main env: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"$VLLM_ENV/bin/python" -c "import importlib.metadata as m; print('SETUP|vLLM env:', m.version('vllm'))"
echo "SETUP|done. Pip cache in $PIP_CACHE_DIR (safe to delete)"
