#!/bin/bash
# One-command runner for the weight-stealing experiment suite on a GPU node.
# Usage:
#   export HF_TOKEN=hf_...   # only needed if running online (HF_HUB_OFFLINE=0)
#   bash scripts/run_on_hpc.sh
# Full console output is saved to results_full/run_<timestamp>.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${PROJECT_DIR}"

if [ -n "${PYTHON_BIN:-}" ]; then
    :
elif [ -x "${PROJECT_DIR}/.venv_overlay/bin/python" ]; then
    PYTHON_BIN="${PROJECT_DIR}/.venv_overlay/bin/python"
elif [ -x "${PROJECT_DIR}/.venv/bin/python" ]; then
    PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

if [ "${HF_HUB_OFFLINE}" = "0" ] && [ -z "${HF_TOKEN:-}" ] && [ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) must be set when HF_HUB_OFFLINE=0." >&2
    exit 1
fi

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
