#!/bin/bash
# Serves one GGUF file with Ollama: ollama.sh GGUF MODEL PORT BATCH MAX_LEN
set -euo pipefail
cd "$(dirname "$0")/.."
export OLLAMA_HOST=127.0.0.1:$3 OLLAMA_NUM_PARALLEL=$4 OLLAMA_CONTEXT_LENGTH=$5
export OLLAMA_MODELS=$PWD/envs/ollama-models OLLAMA_KEEP_ALIVE=-1 OLLAMA_FLASH_ATTENTION=1
# It imports the file while the server runs, and `mac.run` waits until the model is listed.
(
  until curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null; do sleep 0.5; done
  envs/ollama/ollama show "$2" >/dev/null 2>&1 ||
    envs/ollama/ollama create "$2" -f <(printf 'FROM %s\nTEMPLATE "{{ .Prompt }}"\n' "$PWD/$1")
) &
exec envs/ollama/ollama serve
