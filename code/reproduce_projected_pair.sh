#!/usr/bin/env bash
# Reproduce the two native R900 PSD certificates and their final catalogue host pricing.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
round=900
steps=6
if [[ $# == 1 && $1 != --* ]]; then
    output=$(realpath -m "$1")
    cold=1
elif [[ $# == 2 && $1 == --five-step-control ]]; then
    output=$(realpath -m "$2")
    cold=1
    steps=5
elif [[ $# == 6 && $1 == --from-projected ]]; then
    model=$(realpath "$2")
    runs=$(realpath "$3")
    exchanges=$(realpath "$4")
    projected=$(realpath "$5")
    output=$(realpath -m "$6")
    cold=0
else
    echo "Usage: $0 [--five-step-control] EMPTY_OUTPUT | --from-projected MODEL RUNS EXCHANGES PROJECTED EMPTY_OUTPUT" >&2
    exit 2
fi
mkdir -p "$output"
exec {lock_fd}<"$output"
flock -n "$lock_fd" || { echo "Output directory in use." >&2; exit 2; }
if [[ -n "$(ls -A "$output")" ]]; then
    echo "Use an empty output directory." >&2
    exit 2
fi
export MOSEKLM_LICENSE_FILE=${MOSEKLM_LICENSE_FILE:-/root/mosek/mosek.lic}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MALLOC_ARENA_MAX=2
if (( cold )); then
    runs=$output/primary
    bash "$src/reproduce.sh" "$runs" --rounds "$round"
    python=${TURAN_PYTHON:-$runs/venv/bin/python}
    export TURAN_BUILD_DIR="$runs/build"
    model=$runs/model
    projected=$output/projected
    exchanges=$output/exchanges
else
    python=${TURAN_PYTHON:-python3}
fi
for arm in with-root without-root; do
    flags=()
    if [[ $arm == with-root ]]; then flags+=(--fixed-ablation); fi
    run=$runs/$arm
    exchange=$exchanges/$arm
    native=$projected/$arm
    if (( cold )); then
        "$python" -Bu "$src/spectral_exchange.py" "$model" "$run" "$round" "$exchange" \
            --epochs 7 --exact-epochs > "$output/$arm-exchange.jsonl"
        bash "$src/checkpoint_proof.sh" "$exchange/candidate.json" "$exchange" --workers 4 "${flags[@]}"
        mkdir "$exchange/witness"
        ln "$exchange/witness.json" "$exchange/witness/distribution.json"
        "$python" -B "$src/find_family_ray.py" "$exchange/witness.json" 3 5 > "$exchange/witness/ray.json"
        python3 -IB "$src/../verification/check_rayleigh.py" "$exchange/witness.json" "$exchange/witness/ray.json" > "$exchange/witness/rayleigh.json"
        "$python" -Bu "$src/projected_dual_exchange.py" "$model" "$run" "$exchange" "$native" \
            --round "$round" --rank 4 --grow-rank 9 --blocks 24 --steps "$steps" --rotate-incumbent > "$output/$arm-projected.jsonl"
        ln "$output/$arm-projected.jsonl" "$native/iterations.jsonl"
        ln "$native/psd.json" "$native/candidate.json"
        ln "$native/psd-distribution.json" "$native/distribution.json"
        ln "$native/psd-residuals.json" "$native/numerical-residuals.json"
        bash "$src/checkpoint_proof.sh" "$native/psd.json" "$native" --workers 4 "${flags[@]}"
        python3 -IB "$src/../verification/check_projected_exchange.py" "$run" "$exchange" "$native" > "$native/comparison.json"
        if [[ $steps == 5 ]]; then
            diagonal=$native/diagonal
            mkdir "$diagonal"
            ln "$native/diagonal.json" "$diagonal/candidate.json"
            ln "$native/inputs.json" "$native/iterations.jsonl" "$diagonal"
            bash "$src/checkpoint_proof.sh" "$native/diagonal.json" "$diagonal" --workers 4 "${flags[@]}"
            python3 -IB "$src/../verification/check_projected_exchange.py" "$run" "$exchange" "$diagonal" --mode diagonal > "$diagonal/comparison.json"
            python3 -IB "$src/../verification/check_projected_exchange.py" "$run" "$exchange" "$native" --mode both > "$native/modes.json"
            continue
        fi
    fi
    checkpoint=$run/working-masters/$round
    if [[ ! -d $checkpoint ]]; then checkpoint=$run; fi
    stage=$output/host-pricing/$arm
    mkdir -p "$stage"
    "$python" -B "$src/prepare_projected_pricing.py" "$model" "$run" "$checkpoint" "$exchange" "$native" "$stage/captured" --round "$round"
    "$python" -Bu "$src/price_exchange_checkpoint.py" "$model" "$run" "$stage/captured" "$exchange" \
        "$stage/captured/initial-hosts.json" "$stage/fit" --projected "$native" --gap-tolerance 5e-9 > "$stage/pricing.jsonl"
    ln "$stage/captured/initial-hosts.json" "$stage/initial-hosts.json"
    ln "$stage/fit/checkpoint/capture.json" "$stage/capture.json"
    ln "$stage/fit/pricing/declared-hosts.json" "$stage/declared-hosts.json"
    ln "$stage/fit/pricing/recipe.json" "$stage/recipe.json"
    python3 -IB "$src/export_working_dual.py" "$stage/fit/checkpoint" "$stage/fit/pricing/recipe.json" "$stage/candidate.json"
    bash "$src/checkpoint_proof.sh" "$stage/candidate.json" "$stage" --workers 4 "${flags[@]}"
done
python3 -IB "$src/compare.py" "$projected" "$output/matched-native.json" --projected
