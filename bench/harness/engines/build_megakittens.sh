#!/usr/bin/env bash
# Builds the Llama demo of MegaKittens (HazyResearch/Megakernels) for Hopper, on the GPU machine.
#   build_megakittens.sh VENV        run by `cli.py setup`, see `install_script` in configs/engines.toml
#
# This is the first generation, on branch `main`. The current one, `mk-v2`, only has kernels for
# Blackwell GPUs.
set -euo pipefail
VENV=$(realpath "$1")
SRC="$VENV/src/megakernels"
REV=7309cec801537b61fea3b50d7dfe454a6cde578e  # branch main, 2025-06-02
PY="$VENV/bin/python"

git init -q "$SRC"
cd "$SRC"
git fetch -q --depth 1 https://github.com/HazyResearch/Megakernels.git "$REV"
git checkout -q FETCH_HEAD
git submodule update --init --depth 1 ThunderKittens

uv pip install --python "$PY" --torch-backend=auto torch numpy huggingface_hub -e .

# Upstream's Makefile takes the headers and the link flags of Python from `python3-config`, which a
# system Python often lacks. So this runs its command with the headers of uv's own Python, and does
# not link libpython: the interpreter that loads the module already has those symbols.
uv python install 3.12
HEADERS=$("$(uv python find --managed-python 3.12)" -c "import sysconfig; print(sysconfig.get_path('include'))")
SUFFIX=$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYBIND=$("$PY" -c "import pybind11; print(pybind11.get_include())")
export PATH="/usr/local/cuda/bin:$PATH"
nvcc --version | tail -2
cd demos/low-latency-llama
nvcc llama.cu -DNDEBUG -Xcompiler=-fPIE --expt-extended-lambda --expt-relaxed-constexpr \
    -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing --use_fast_math \
    -forward-unknown-to-host-compiler -O3 -Xptxas=--warn-on-spills -std=c++20 -x cu \
    -lrt -lpthread -ldl -lcuda -lcudadevrt -lcudart_static -lcublas -lineinfo \
    -I"$SRC/ThunderKittens/include" -I"$SRC/include" -I"$PYBIND" -I"$HEADERS" \
    -shared -fPIC -DKITTENS_HOPPER -arch=sm_90a -o "mk_llama$SUFFIX" 2>&1 | tail -40
"$PY" -c "import torch, mk_llama; print('mk_llama imports, torch', torch.__version__)"
