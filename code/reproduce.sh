#!/usr/bin/env bash
# Usage: bash code/reproduce.sh [output-directory] [--resume] [--rounds N] [--symmetry-pricing]
set -euo pipefail
out=/tmp/turan-cold-reproduction
if [[ $# -gt 0 && $1 != --* ]]; then out=$(realpath -m "$1"); shift; fi
resume=
rounds=0
pricing_options=()
while (($#)); do
    case "$1" in
        --resume) resume=--resume; shift ;;
        --symmetry-pricing) pricing_options=(--symmetry-pricing); shift ;;
        --rounds)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive round budget." >&2; exit 2; }
            rounds=$2
            shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
cd "$(dirname "$0")"
src=$PWD
mkdir -p "$out"
if [[ -z "$resume" && -n "$(ls -A "$out")" ]]; then
    echo "A cold run needs an empty output directory. Use --resume for this run's own checkpoints." >&2
    exit 2
fi
exec 9>"$out/.run.lock"
flock -n 9 || { echo "A reproduction is already active here." >&2; exit 2; }
export MOSEKLM_LICENSE_FILE=${MOSEKLM_LICENSE_FILE:-/root/mosek/mosek.lic}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=32 MALLOC_ARENA_MAX=4
platform=${MOSEK_HOME:-/opt/mosek/11.2/tools/platform/linux64x86}
test -f "$platform/h/mosek.h"
export TURAN_BUILD_DIR="$out/build"
mkdir -p "$out/model" "$out/logs" "$TURAN_BUILD_DIR"
if [[ -z "${TURAN_PYTHON:-}" ]]; then
    if [[ ! -x "$out/venv/bin/python" ]]; then
        python3 -m venv "$out/venv"
        "$out/venv/bin/pip" install -r "$src/requirements.txt"
    fi
    TURAN_PYTHON="$out/venv/bin/python"
fi
bash "$src/build.sh"
py="$TURAN_PYTHON"
model="$out/model"
if [[ ! -f "$model/orbits.json" ]]; then
    "$TURAN_BUILD_DIR/catalog" "$model/catalog.bin" | tee "$out/logs/enumeration.log"
    "$py" "$src/model.py" "$model" | tee "$out/logs/model.log"
    "$py" "$src/orbits.py" "$model" | tee "$out/logs/orbits.log"
fi
"$py" "$src/check_model.py" "$model" | tee "$out/logs/equivalence.log"
"$py" "$src/check_catalog.py" "$model" | tee "$out/logs/catalog-equivalence.log"
run_arm() (
    set -euo pipefail
    arm=$1
    shift
    mkdir -p "$out/$arm"
    ulimit -v 44040192
    "$py" -u "$src/search.py" "$model" "$out/$arm" "$@" "${pricing_options[@]}" --rounds "$rounds" --tolerance "${TURAN_TOLERANCE:-8e-8}" | tee -a "$out/logs/$arm.log"
    audit_tol=$("$py" -c 'import sys; print(min(1e-7, float(sys.argv[1])))' "${TURAN_TOLERANCE:-1e-7}")
    ray="$out/logs/$arm-ray.json"
    if [[ $rounds == 0 ]]; then
        "$py" "$src/audit_convergence.py" "$model" "$out/$arm" --tolerance "$audit_tol" --ray "$ray" | tee "$out/logs/$arm-residuals.log"
        "$py" "$src/../verification/check_rayleigh.py" "$out/$arm/distribution.json" "$ray" > "$out/logs/$arm-rayleigh.json"
    elif [[ -s "$out/$arm/witnesses/round-$rounds.json" && -s "$out/$arm/incumbent-$rounds.json" ]]; then
        ray="$out/logs/$arm-round-$rounds-ray.json"
        "$py" "$src/audit_convergence.py" "$model" "$out/$arm" --round "$rounds" --tolerance "$audit_tol" --ray "$ray" | tee "$out/logs/$arm-round-$rounds-residuals.log"
        "$py" "$src/../verification/check_rayleigh.py" "$out/$arm/witnesses/round-$rounds.json" "$ray" > "$out/logs/$arm-round-$rounds-rayleigh.json"
    fi
)
run_arm with-root &
left=$!
run_arm without-root --without-perturbation &
right=$!
status=0
wait "$left" || status=1
wait "$right" || status=1
(( status == 0 )) || exit "$status"
study="$out"
if [[ $rounds != 0 ]]; then study="$out/checkpoints/$rounds"; fi
for arm in with-root without-root; do
    options=()
    if [[ "$arm" == with-root ]]; then options+=(--fixed-ablation); fi
    candidate="$out/$arm/converged.json"
    if [[ $rounds != 0 ]]; then
        candidate=$("$py" - "$out/$arm" "$rounds" <<'PY'
import json
import sys
from pathlib import Path

arm, budget = Path(sys.argv[1]), int(sys.argv[2])
snapshot = arm / f"incumbent-{budget}.json"
terminal = arm / "residuals.json"
if snapshot.is_file():
    print(snapshot)
elif terminal.is_file() and json.loads(terminal.read_bytes())["iteration"] <= budget:
    print(arm / "converged.json")
elif (arm / "state.json").is_file() and json.loads((arm / "state.json").read_bytes())["iteration"] == budget:
    print(arm / "best.json")
else:
    sys.exit(f"No saved certificate candidate for round {budget} in {arm}")
PY
)
        echo "Round budget $rounds, $arm source: $candidate"
    fi
    bash "$src/checkpoint_proof.sh" "$candidate" "$study/$arm" "${options[@]}"
    cat "$study/$arm/verification.log"
    if [[ $rounds == 0 ]]; then
        model_options=()
        if [[ $arm == without-root ]]; then model_options+=(--without-perturbation); fi
        audit_tol=$("$py" -c 'import sys; from fractions import Fraction; print(min(Fraction(1,10**7), Fraction(sys.argv[1])))' "${TURAN_TOLERANCE:-1e-7}")
        python3 -IB "$src/../verification/independent_verify.py" "$study/$arm/certificate.json" \
            --distribution "$out/$arm/distribution.json" > "$out/logs/$arm-pairing.log"
        python3 -B "$src/audit_rational_pair.py" "$out/$arm/distribution.json" "$study/$arm/certificate.json" "$study/$arm/verification.log" \
            --tolerance "$audit_tol" "${model_options[@]}" --pairing-log "$out/logs/$arm-pairing.log" > "$out/logs/$arm-rational-audit.json"
    fi
done
python3 "$src/compare.py" "$study" "$study/comparison.json"
if [[ $rounds != 0 ]]; then exit 0; fi
mkdir -p "$out/auxiliary-sensitivity"
"$py" "$src/auxiliary_sensitivity.py" "$model" "$out/with-root/converged.json" "$out/auxiliary-sensitivity/solution.json" | tee "$out/auxiliary-sensitivity/selection.log"
bash "$src/checkpoint_proof.sh" "$out/auxiliary-sensitivity/solution.json" "$out/auxiliary-sensitivity" --fixed-ablation
TURAN_PYTHON="$py" bash "$src/cut_sensitivity.sh" "$model" "$out/cut-sensitivity"
