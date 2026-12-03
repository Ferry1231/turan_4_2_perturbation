#!/usr/bin/env bash
# Compare two eigenvector budgets for the four perturbation blocks.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
model=$(realpath "$1")
dest=$(realpath -m "$2")
py=${TURAN_PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
for count in 3 6; do
    run="$dest/$count"
    mkdir -p "$run"
    (
        ulimit -v 44040192
        "$py" -u "$src/search.py" "$model" "$run" --rounds 26 --perturbation-directions "$count" | tee -a "$run/run.log"
        bash "$src/checkpoint_proof.sh" "$run/best.json" "$run/proof" --fixed-ablation
    )
done
