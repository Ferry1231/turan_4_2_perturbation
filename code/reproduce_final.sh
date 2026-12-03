#!/usr/bin/env bash
# Regenerate the numerical experiments from combinatorial definitions.
set -euo pipefail
if [[ $# != 1 ]]; then echo "Usage: $0 NEW_DIRECTORY" >&2; exit 2; fi
src=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1")
mkdir "$out"
py=${TURAN_PYTHON:-python3}
export TURAN_BUILD_DIR="$out/build" MOSEKLM_LICENSE_FILE=${MOSEKLM_LICENSE_FILE:-/root/mosek/mosek.lic}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MALLOC_ARENA_MAX=4
model="$out/model"
mkdir "$model"
bash "$src/build.sh"
"$TURAN_BUILD_DIR/catalog" "$model/catalog.bin"
"$py" -B "$src/model.py" "$model"
"$py" -B "$src/orbits.py" "$model"
"$py" -B "$src/check_model.py" "$model"
"$py" -B "$src/check_catalog.py" "$model"

for model_arm in standard without-root with-root; do
    run="$out/$model_arm"
    options=()
    proof_options=()
    rounds=950
    if [[ $model_arm != with-root ]]; then options+=(--without-perturbation); else proof_options+=(--fixed-ablation); fi
    if [[ $model_arm == standard ]]; then options+=(--without-stationarity); rounds=700; fi
    "$py" -Bu "$src/search.py" "$model" "$run" --rounds "$rounds" "${options[@]}" | tee "$out/$model_arm.jsonl"
    bash "$src/checkpoint_proof.sh" "$run/incumbent-700.json" "$out/control-700/$model_arm" "${proof_options[@]}"
    [[ $rounds == 950 ]] || continue
    exchange="$out/exchange-$model_arm"
    "$py" -Bu "$src/spectral_exchange.py" "$model" "$run" 950 "$exchange" --epochs 7 --exact-epochs
    cp "$exchange/witness.json" "$exchange/distribution.json"
    bash "$src/checkpoint_proof.sh" "$exchange/candidate.json" "$exchange" "${proof_options[@]}"
    input="$out/input-$model_arm"
    fit="$out/fit-$model_arm"
    "$py" -B "$src/prepare_projected_pricing.py" "$model" "$run" "$run" "$exchange" "$input" --round 950
    "$py" -Bu "$src/price_exchange_checkpoint.py" "$model" "$run" "$input" "$exchange" "$input/initial-hosts.json" "$fit" --gap-tolerance 5e-9
    "$py" -B "$src/export_working_dual.py" "$fit/checkpoint" "$fit/pricing/recipe.json" "$out/candidate-$model_arm.json"
    bash "$src/checkpoint_proof.sh" "$out/candidate-$model_arm.json" "$out/final/$model_arm" "${proof_options[@]}"
done
python3 -IB "$src/compare.py" "$out/final" "$out/final/comparison.json"
