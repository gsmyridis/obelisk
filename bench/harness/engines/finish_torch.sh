#!/usr/bin/env bash
# Removes the package `kernels` from the venv of transformers, on the GPU machine.
#   finish_torch.sh VENV         run by `cli.py setup`, see `install_script` in configs/engines.toml
#
# For weights of 4 bits (GPT-OSS), transformers downloads kernels when it loads the model. Engines run
# offline, so loading would fail. Without the package, transformers converts the weights to bf16
# instead, which is exact: a weight has 2 significant bits, and
# its scale is a power of two.
set -euo pipefail
uv pip uninstall --python "$1/bin/python" kernels
