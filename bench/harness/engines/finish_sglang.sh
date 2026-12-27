#!/usr/bin/env bash
# Completes the CUDA toolkit in SGLang's venv, so that it can link kernels, on the GPU machine.
#   finish_sglang.sh VENV        run by `cli.py setup`, see `install_script` in configs/engines.toml
#
# SGLang and FlashInfer compile kernels when the server starts. They link with -lcudart from
# $CUDA_HOME/lib64, but the pip package calls that directory `lib` and has no unversioned name.
set -euo pipefail
TOOLKIT=$(realpath "$1"/lib/python3.*/site-packages/nvidia/cu13)
ln -sfn lib "$TOOLKIT/lib64"
ln -sf libcudart.so.13 "$TOOLKIT/lib/libcudart.so"
"$TOOLKIT/bin/nvcc" --version | tail -2
