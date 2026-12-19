#!/usr/bin/env bash
set -euo pipefail
: "${DIFFII_PYTHON:?Set the independent environment Python}"
: "${DIFFII_DEPLOYMENT:?Set the private deployment JSON path}"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=42
stage="$1"
arguments=()
if [[ "$stage" == train || "$stage" == evaluate ]]; then
    seeds=(42 123 2026)
    task_id="${SLURM_ARRAY_TASK_ID:?Array task ID required}"
    export PYTHONHASHSEED="${seeds[$task_id]}"
    arguments+=(--seed "$PYTHONHASHSEED")
fi
exec srun --ntasks=1 "$DIFFII_PYTHON" -u -m diffii "$stage" --deployment "$DIFFII_DEPLOYMENT" "${arguments[@]}"
