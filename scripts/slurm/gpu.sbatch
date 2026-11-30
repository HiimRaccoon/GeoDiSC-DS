#!/usr/bin/env bash
set -euo pipefail
: "${GEOBENCH_CONDA_SH:?Set the privately verified Conda activation path}"
: "${GEOBENCH_CONDA_ENV:?Set the verified environment name or path}"
source "$GEOBENCH_CONDA_SH"
conda activate "$GEOBENCH_CONDA_ENV"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
step=
stop_requested=0
request_stop() {
    stop_requested=1
    # Signals to this batch shell request a safe boundary; forced scheduler termination may kill the step.
    if [[ -n "$step" ]]; then kill -USR1 "$step" 2>/dev/null || true; fi
}
trap request_stop USR1 TERM
srun --ntasks=1 python -m geobench execute-job --root "$1" --manifest "$2" --index "${SLURM_ARRAY_TASK_ID:?}" &
step=$!
if (( stop_requested )); then request_stop; fi
while :; do
    status=0
    wait "$step" || status=$?
    if kill -0 "$step" 2>/dev/null; then continue; fi
    exit "$status"
done
