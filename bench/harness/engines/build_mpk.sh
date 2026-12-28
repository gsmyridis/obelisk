#!/usr/bin/env bash
# Builds MPK (Mirage Persistent Kernel) from source into an existing venv, on the GPU machine.
#   build_mpk.sh VENV        run by `cli.py setup`, see `install_script` in configs/engines.toml
set -euo pipefail
VENV=$(realpath "$1")
SRC="$VENV/src/mirage"
REV=12b0502caffe35a97fbb54616843bc1b644a7aff  # branch mpk, 2026-11-30

export LIBRARY_PATH=/usr/local/cuda/lib64/stubs
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
nvcc --version | tail -2

git init -q "$SRC"
cd "$SRC"
git fetch -q --depth 1 https://github.com/mirage-project/mirage.git "$REV"
git checkout -q FETCH_HEAD
# deps/z3 is not needed: the build links the z3-solver wheel.
git submodule update --init --depth 1 deps/cutlass deps/json

# Upstream bug at REV: #747 passes a 15th template argument to the Hopper attention kernel but
# has 14 placeholders, so no graph with that kernel can be generated. Add the missing one.
"$VENV/bin/python" - src/kernel/task_register.cc <<'PATCH'
import sys
path = sys.argv[1]
text = open(path).read()
old = """multitoken_paged_attention_hopper_impl<bfloat16, $, $, $, $, "
         "$, $, $, $, $, "
         "$, $, $, $, $>("""
assert text.count(old) == 1, "the Hopper attention fix no longer applies"
open(path, "w").write(text.replace(old, old.replace("$>(", "$, $>(")))
PATCH

PY="$VENV/bin/python"
uv pip install --python "$PY" --torch-backend=auto -r requirements.txt setuptools wheel
# In the venv, not in an isolated build, so that build and run time share one libz3.
PATH="$VENV/bin:$PATH" uv pip install --python "$PY" --no-build-isolation -v -e . 2>&1 | tail -40
cd /
"$PY" -c "import torch, mirage; assert torch.cuda.is_available(); print('mirage imports, torch', torch.__version__)"
