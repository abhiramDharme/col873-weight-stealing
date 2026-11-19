#!/bin/bash
# One-command runner for the COL873 weight-stealing experiment suite on the IITD HPC A100 node.
# Usage (inside the A100 interactive shell in tmux session `col873_a100`):
#   bash scripts/run_on_hpc.sh
# Full console output is also saved to results_full/run_<timestamp>.log

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR}"
cd "${PROJECT_DIR}"

if [ -x "${PROJECT_DIR}/.venv_overlay/bin/python" ]; then
    PYTHON_BIN="${PROJECT_DIR}/.venv_overlay/bin/python"
else
    PYTHON_BIN="python3"
fi

export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
# export HF_TOKEN="<set_via_env>"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="*"

mkdir -p "${PROJECT_DIR}/results_full"
LOG_FILE="${PROJECT_DIR}/results_full/run_$(date +%Y%m%d_%H%M%S).log"

{
    echo "=== Host & GPU Check ==="
    hostname
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    echo "Using Python: ${PYTHON_BIN}"

    echo "=== Running Unit Tests (Sandbox + LoRA Math) ==="
    "${PYTHON_BIN}" -m unittest -v tests/test_core.py

    echo "=== Running Full Experiment Suite ==="
    "${PYTHON_BIN}" scripts/run_full_experiments.py \
        --runs-dir "${PROJECT_DIR}/col873_artifacts/runs" \
        --data-dir "${PROJECT_DIR}/data" \
        --output-dir "${PROJECT_DIR}/results_full" \
        --local-files-only \
        "$@"
} 2>&1 | tee "${LOG_FILE}"
