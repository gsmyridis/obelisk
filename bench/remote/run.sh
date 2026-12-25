#!/usr/bin/env bash
# Runs ON THE POD (launched under nohup by launch_runpod.py).
#   remote/run.sh CONFIG RUN_ID [harness filters, e.g. --backends vllm --models Qwen/Qwen3-1.7B]
# Writes the exit status to ./DONE when finished, success or not; the laptop polls for it.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=$1
RUN_ID=$2
shift 2

rm -f DONE
trap 'echo $? > DONE' EXIT

export HF_HOME=${HF_HOME:-/root/hf}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/.cache/uv}
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_ENABLE_HF_TRANSFER=0

# Always the current uv: images ship old ones, whose --torch-backend=auto does not know recent
# CUDA versions and silently installs the CPU build of torch.
curl -LsSf https://astral.sh/uv/install.sh | sh
hash -r
uv --version

[ -x envs/harness/bin/python ] || uv venv --python 3.12 envs/harness
PY=envs/harness/bin/python

echo "== provision $(date -u +%FT%TZ)"
$PY -m harness.provision --config "$CONFIG" "$@"
echo "== run $(date -u +%FT%TZ)"
$PY -m harness.run --config "$CONFIG" --run-id "$RUN_ID" "$@"
echo "== done $(date -u +%FT%TZ)"
