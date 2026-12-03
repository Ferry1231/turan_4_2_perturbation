#!/usr/bin/env bash
# Regenerate all numerical experiments (700-round cold controls and locked R950 proofs)
# from combinatorial definitions and verify every certificate independently.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1")
mkdir "$out"
py=${TURAN_PYTHON:-python3}
export TURAN_BUILD_DIR="$out/build"
export MOSEKLM_LICENSE_FILE=${MOSEKLM_LICENSE_FILE:-/root/mosek/mosek.lic}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MALLOC_ARENA_MAX=4

model="$out/model"
mkdir "$model"
bash "$src/build.sh"
"$TURAN_BUILD_DIR/catalog" "$model/catalog.bin"
"$py" -B "$src/model.py" all "$model"

for model_arm in standard without-root with-root; do
    run="$out/$model_arm"
    options=()
    proof_options=()
    rounds=950
    if [[ $model_arm != with-root ]]; then
        options+=(--without-perturbation)
    else
        proof_options+=(--fixed-ablation)
    fi
    if [[ $model_arm == standard ]]; then
        options+=(--without-stationarity)
        rounds=700
    fi

    "$py" -Bu "$src/search.py" "$model" "$run" --rounds "$rounds" "${options[@]}" | tee "$out/$model_arm.jsonl"
    python3 -B "$src/certify.py" proof "$run/incumbent-700.json" "$out/control-700/$model_arm" "${proof_options[@]}"
    [[ $rounds == 950 ]] || continue

    exchange="$out/exchange-$model_arm"
    "$py" -Bu "$src/exchange.py" "$model" "$run" 950 "$exchange" --epochs 7 --exact-epochs
    cp "$exchange/witness.json" "$exchange/distribution.json"
    python3 -B "$src/certify.py" proof "$exchange/candidate.json" "$exchange" "${proof_options[@]}"

    input="$out/input-$model_arm"
    fit="$out/fit-$model_arm"
    "$py" -B "$src/pricing.py" prepare "$model" "$run" "$run" "$exchange" "$input" --round 950
    "$py" -Bu "$src/pricing.py" price "$model" "$run" "$input" "$exchange" "$input/initial-hosts.json" "$fit" --gap-tolerance 5e-9
    "$py" -B "$src/pricing.py" export "$fit/checkpoint" "$fit/pricing/recipe.json" "$out/candidate-$model_arm.json"
    python3 -B "$src/certify.py" proof "$out/candidate-$model_arm.json" "$out/final/$model_arm" "${proof_options[@]}"
done

python3 -IB "$src/certify.py" compare "$out/final" "$out/final/comparison.json"
