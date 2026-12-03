#!/usr/bin/env bash
# Reproduce the matched five- and seven-exchange studies from seven-vertex cold starts.
set -euo pipefail
run_arm() (
    set -eCuo pipefail
    arm=$1
    options=()
    if [[ $arm == with-root ]]; then options+=(--fixed-ablation); fi
    work="$out/numerical/$arm"
    # Each arm takes its distribution and factors exclusively from its own cold history.
    "$python" -Bu "$src/spectral_exchange.py" "$model" "$runs/$arm" "$round" "$work" \
        --epochs 7 --exact-epochs --keep-epoch 5 > "$out/$arm.jsonl"
    bash "$src/checkpoint_proof.sh" "$work/checkpoints/5/candidate.json" "$out/five/$arm" --workers 12 "${options[@]}"
    bash "$src/checkpoint_proof.sh" "$work/candidate.json" "$out/seven/$arm" --workers 12 "${options[@]}"
)

main() {
    src=$(cd "$(dirname "$0")" && pwd)
    round=650
    if [[ ${1:-} == --round ]]; then
        if [[ ! ${2:-} =~ ^[1-9][0-9]*$ ]]; then
            echo "The primary round must be a positive integer." >&2
            exit 2
        fi
        round=$2
        shift 2
    fi
    if [[ ${1:-} == --checkpoints && $# == 4 ]]; then
        model=$(realpath "$2")
        runs=$(realpath "$3")
        out=$(realpath -m "$4")
        python=${TURAN_PYTHON:-python3}
    elif [[ $# == 1 && $1 != --* ]]; then
        runs=$(realpath -m "$1")
        bash "$src/reproduce.sh" "$runs" --rounds "$round"
        model="$runs/model"
        out="$runs/spectral-exchange-$round"
        python=${TURAN_PYTHON:-"$runs/venv/bin/python"}
        export TURAN_BUILD_DIR="$runs/build"
    else
        echo "Usage: $0 [--round N] {EMPTY_COLD_RUN | --checkpoints MODEL PRIMARY_RUNS EMPTY_OUTPUT}" >&2
        exit 2
    fi

    mkdir -p "$out"
    exec {out_fd}<"$out"
    flock -n "$out_fd" || { echo "The output directory is in use." >&2; exit 2; }
    if [[ -n "$(ls -A "$out")" ]]; then
        echo "The spectral-exchange output directory must be empty." >&2
        exit 2
    fi
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MALLOC_ARENA_MAX=4
    export MOSEKLM_LICENSE_FILE=${MOSEKLM_LICENSE_FILE:-/root/mosek/mosek.lic}
    run_arm with-root &
    left=$!
    run_arm without-root &
    right=$!
    status=0
    wait "$left" || status=1
    wait "$right" || status=1
    (( status == 0 )) || exit "$status"
    for budget in five seven; do
        python3 -B "$src/compare.py" "$out/$budget" "$out/$budget/comparison.json"
    done
}

{ main "$@"; exit; }
