#!/bin/sh
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_MODELS="${CSA_MODEL_DIR:-$HOME/Library/Application Support/CSA Grader/models}"
export OLLAMA_NO_CLOUD=1
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_CONTEXT_LENGTH=12288
CSA_RUNTIME_DIR="${CSA_RUNTIME_DIR:-$HOME/Library/Caches/csa-grader/ollama-0.40.12}"
if [ -x "$CSA_RUNTIME_DIR/ollama" ]; then
    exec "$CSA_RUNTIME_DIR/ollama" serve
fi
exec ollama serve
