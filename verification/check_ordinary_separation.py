"""Locate an ordinary certificate square separated from the full uncapped retained dictionary."""

import argparse
import json
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code"))
from check_full_spectrum import FAMILIES, family_matrices, flag_types
from check_working_columns import QuadraticForm
from compare import read_proof
from independent_verify import read_distribution


def analyze(
    proof, witness, budget_file, pairing_file, spectrum_file=None, rayleigh_file=None
):
    budget = json.loads(budget_file.read_bytes())
    enclosure = json.loads((witness / "enclosure.json").read_bytes())
    law = witness / "distribution.json"
    rows, weights, den, digest = read_distribution(law)
    verified = read_proof(proof)
    text = pairing_file.read_text()
    pairing, _ = json.JSONDecoder().raw_decode(text[text.index("{") :])
    density = Fraction(enclosure["density"])
    if (
        digest != enclosure["distribution_sha256"]
        or digest != budget["distribution_sha256"]
        or digest != pairing["distribution_sha256"]
        or sum(weights) != 1
        or min(weights) < 0
        or budget["ordinary_state_sha256"] != enclosure["state_sha256"]
        or Fraction(enclosure["trace_slack"])
        or Fraction(enclosure["degree_moment"])
        or Fraction(budget["ordinary_optimum_lower"]) != density
        or Fraction(pairing["density"]) != density
        or budget["augmented_certificate_sha256"] != verified["sha256"]
        or not text.startswith("Certificate SHA-256 " + verified["sha256"] + "\n")
    ):
        raise ValueError(
            "The uncapped ordinary law, augmented certificate and Jensen proof must match"
        )
    cert = json.loads((proof / "certificate.json").read_bytes())
    ordinary = Fraction(pairing["ordinary_square_contribution"])
    root = Fraction(pairing["perturbation_square_contribution"])
    target = Fraction(verified["target"])
    slack = Fraction(pairing["average_host_slack"])
    penalty = Fraction(budget["maximum_four_root_expectation_deficit"])
    if (
        ordinary >= 0
        or root < -penalty
        or slack < 0
        or Fraction(pairing["stationarity_contribution"])
        or density + ordinary + root + slack != target
        or Fraction(pairing["target"]) != target
        or density - penalty - target
        != Fraction(budget["lower_minus_independent_target"])
    ):
        raise ArithmeticError(
            "The signed host average or the four-root deficit bound fails"
        )
    block = min(
        (r for r in pairing["block_pairings"] if not r["second"]),
        key=lambda r: Fraction(r["value"]),
    )
    s, l, root_mask = (block[k] for k in ("s", "l", "root"))
    (gram,) = [
        b
        for b in cert["blocks"]
        if (b["s"], b["l"], b["root"], b["second"]) == (s, l, root_mask, False)
    ]
    units = [(h, int(w * den)) for (h, _), w in zip(rows, weights, strict=True)]
    spec, matrix, divisor = next(
        item
        for item in family_matrices(s, l, units, den, False)
        if item[0]["root"] == root_mask
    )
    if gram["flags"] != spec["flags"]:
        raise ValueError(
            "The direct family and the certificate use different flag coordinates"
        )
    form = QuadraticForm(matrix)
    total = Fraction()
    chosen = None
    negative = 0
    for i, (weight, v) in enumerate(gram["terms"]):
        value = Fraction(form.evaluate(v), divisor * max(map(abs, v)) ** 2)
        contribution = Fraction(weight, cert["den"]) * value
        total += contribution
        negative += value < 0
        if chosen is None or contribution < chosen[0]:
            chosen = (contribution, i, value)
    if total != Fraction(block["value"]) or chosen is None or chosen[0] >= 0:
        raise ArithmeticError(
            "The independent square sum differs from the negative block pairing"
        )
    contribution, i, value = chosen
    weight, v = gram["terms"][i]
    out = {
        "distribution_sha256": digest,
        "augmented_certificate_sha256": verified["sha256"],
        "ordinary_state_sha256": enclosure["state_sha256"],
        "checked_retained_ordinary_columns": enclosure["retained_columns"],
        "augmented_target": str(target),
        "density": str(density),
        "mean_score": str(target - slack),
        "host_slack": str(slack),
        "stationarity": "0",
        "ordinary_expectation": str(ordinary),
        "perturbation_expectation": str(root),
        "most_negative_ordinary_block": [s, l, root_mask],
        "block_expectation": str(total),
        "block_squares": len(gram["terms"]),
        "negative_squares_in_block": negative,
        "square_index": i,
        "integer_weight": weight,
        "certificate_denominator": cert["den"],
        "direction": {**spec, "second": False, "aux": cert["aux"], "vector": v},
        "normalized_square_expectation": str(value),
        "weighted_square_expectation": str(contribution),
        "uniform_distance_from_retained_cone_lower": str(-value),
    }
    if rayleigh_file is not None:
        direct = json.loads(rayleigh_file.read_bytes())
        ray_bytes = (
            json.dumps(out["direction"], separators=(",", ":")) + "\n"
        ).encode()
        if (
            direct["ray_sha256"] != sha256(ray_bytes).hexdigest()
            or direct["distribution_sha256"] != digest
            or Fraction(direct["rayleigh_quotient"]) * sum(x * x for x in v)
            != value * max(map(abs, v)) ** 2
        ):
            raise ArithmeticError(
                "The ordered-host Rayleigh test differs on the selected certificate square"
            )
    if spectrum_file is not None:
        spectrum = json.loads(spectrum_file.read_bytes())
        blocks = spectrum["blocks"]
        expected = sorted(
            (s, size, spec["root"], len(spec["flags"]))
            for s, size in FAMILIES
            for spec in flag_types(s, size)
        )
        observed = sorted(
            (b["root_size"], b["flag_size"], b["root_mask"], b["dimension"])
            for b in blocks
        )
        if (
            spectrum["distribution_sha256"] != digest
            or not spectrum["all_above_bound"]
            or observed != expected
            or any(
                b["perturbation"] or Fraction(b["positive_residual_margin"]) <= 0
                for b in blocks
            )
        ):
            raise ValueError(
                "Expected a complete integer ordinary-spectrum bound on this law"
            )
        shift = -Fraction(spectrum["strict_lower_bound"])
        if shift <= 0:
            raise ArithmeticError("Invalid ordinary spectral shift")
        out["ordinary_spectrum_sha256"] = sha256(spectrum_file.read_bytes()).hexdigest()
        out["universal_new_ordinary_trace_lower"] = str(
            max(0, density - penalty - target) / shift
        )
        out["fixed_root_new_ordinary_trace_lower"] = str(-ordinary / shift)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("augmented", "ordinary_witness", "jensen_bound", "pairing"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--spectrum", type=Path)
    parser.add_argument(
        "--rayleigh",
        type=Path,
        help="Cross-check the selected vector against an independently scored Rayleigh report.",
    )
    a = parser.parse_args()
    print(
        json.dumps(
            analyze(
                a.augmented,
                a.ordinary_witness,
                a.jensen_bound,
                a.pairing,
                a.spectrum,
                a.rayleigh,
            ),
            indent=2,
        )
    )
