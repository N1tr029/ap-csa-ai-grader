#!/bin/sh
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
CSA_ANALYSIS_PYTHON="${CSA_ANALYSIS_PYTHON:-$HOME/Library/Caches/csa-grader/python/bin/python}"
if [ ! -x "$CSA_ANALYSIS_PYTHON" ]; then
    CSA_ANALYSIS_PYTHON=python3
fi
exec "$CSA_ANALYSIS_PYTHON" "$PROJECT_DIR/scripts/plot_results.py" "$@"
