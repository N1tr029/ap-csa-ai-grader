#!/bin/sh
set -eu
export OLLAMA_HOST=127.0.0.1:11435
CSA_RUNTIME_DIR="${CSA_RUNTIME_DIR:-$HOME/Library/Caches/csa-grader/ollama-0.40.12}"
if [ -x "$CSA_RUNTIME_DIR/ollama" ]; then
    exec "$CSA_RUNTIME_DIR/ollama" pull "${1:-qwen3:4b}"
fi
exec ollama pull "${1:-qwen3:4b}"
