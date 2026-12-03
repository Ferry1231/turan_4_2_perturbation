#!/usr/bin/env bash
# Replay the LP, recover a witness at its objective, and verify the expanded certificate.
set -euo pipefail
alignment=()
if [[ ${1:-} == --degree-anchors && $# -ge 4 ]]; then
    alignment=(--degree-anchors "$2" "$3" "$4")
    shift 4
fi
if [[ $# != 5 ]]; then
    echo "Usage: $0 [--degree-anchors A B C] MODEL COLD_CHECKPOINT DECLARED_HOSTS INPUT_MASSES NEW_OUTPUT" >&2
    exit 2
fi
model=$(realpath "$1")
checkpoint=$(realpath "$2")
declared=$(realpath "$3")
witness=$(realpath "$4")
out=$(realpath -m "$5")
src=$(cd "$(dirname "$0")" && pwd)
ver="$src/../verification"
py=${TURAN_PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MALLOC_ARENA_MAX=2
export MOSEKLM_LICENSE_FILE=${MOSEKLM_LICENSE_FILE:-/root/mosek/mosek.lic}
mkdir "$out"
"$py" -B "$src/price_working_hosts.py" "$model" "$checkpoint" "$declared" "$out/pricing" | tee "$out/pricing.log"
cp "$out/pricing/recipe.json" "$out/recipe.json"
cp "$out/pricing/declared-hosts.json" "$out/declared-hosts.json"
python3 -B "$src/align_working_density.py" "$witness" "$out/recipe.json" "$out/distribution.json" "${alignment[@]}"
python3 -B - "$out" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
out = Path(sys.argv[1])
r = json.loads((out / "recipe.json").read_bytes())
r["distribution_sha256"] = sha256((out / "distribution.json").read_bytes()).hexdigest()
(out / "dual.json").write_text(json.dumps(r, indent=2) + "\n")
PY
python3 -B "$src/export_working_dual.py" "$checkpoint" "$out/dual.json" "$out/candidate.json"
proof_options=()
model_options=()
perturb=$(python3 -c 'import json,sys;print(int(json.load(open(sys.argv[1]))["perturb"]))' "$checkpoint/origin.json")
if [[ $perturb == 1 ]]; then proof_options+=(--fixed-ablation); else model_options+=(--without-perturbation); fi
bash "$src/checkpoint_proof.sh" "$out/candidate.json" "$out" --workers 12 "${proof_options[@]}"
python3 -IB "$ver/independent_verify.py" "$out/certificate.json" --distribution "$out/distribution.json" > "$out/pairing.log"
pair_status=0
python3 -B "$src/audit_rational_pair.py" "$out/distribution.json" "$out/certificate.json" "$out/verification.log" \
    --tolerance 1/10000000 "${model_options[@]}" --pairing-log "$out/pairing.log" > "$out/rational-audit.json" || pair_status=$?
slot=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["slot"])' "$checkpoint/capture.json")
"$py" -B "$src/audit_working_master.py" "$model" "$checkpoint/state.json" "$checkpoint/.incumbent-$slot.json" "$out/distribution.json" \
    --declared-hosts "$out/declared-hosts.json" --retained-dual "$out/dual.json" --selected-incumbent "$out/candidate.json" > "$out/working-audit.json"
"$py" -B "$src/export_working_scales.py" "$model" "$checkpoint" "$out/declared-hosts.json" "$out/scale-hosts.json"
python3 -B "$ver/check_working_columns.py" "$checkpoint" "$out/distribution.json" "$out/declared-hosts.json" \
    "$out/scale-hosts.json" "$out/dual.json" "$ver/working-hosts.txt" > "$out/column-audit.json"
python3 -B - "$out/working-audit.json" "$out/rational-audit.json" "$pair_status" <<'PY'
from fractions import Fraction
import json, sys
with open(sys.argv[1]) as f:
    report = json.load(f)
with open(sys.argv[2]) as f:
    exact = json.load(f)
tol = Fraction(exact["tolerance"])
r = exact["scalar_residuals"]
pairings = {"average_host_slack", "sum_absolute_block_pairings"}
if not pairings.issubset(r) or int(sys.argv[3]) != int(not exact["within_tolerance"]):
    sys.exit("Incomplete exact complementarity audit.")
if any(Fraction(v) >= tol for k, v in r.items() if k not in pairings):
    sys.exit("Rational witness exceeds the working objective or affine tolerance.")
selected = report["selected_incumbent_replay"]
if not report["supplied_working_within_tolerance"] or not selected["working_within_tolerance"]:
    sys.exit("Recovered witness exceeds the tolerance against the independently resolved master.")
print("Recovered working-LP witness and rational certificate passed.")
full = exact["within_tolerance"] and report["supplied_within_tolerance"] and selected["within_tolerance"]
print("Full complementarity and working tolerances:", "PASS" if full else "FAIL")
PY
python3 -B "$ver/check_dual_rounding.py" "$out" > "$out/rounding-audit.json"
