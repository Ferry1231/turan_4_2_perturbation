"""Decompose a matched certificate difference on the same exact blow-up distributions."""

import argparse
import json
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from compare import read_proof


def contributions(law, gamma):
    density, station, ordinary, root, score = (
        Fraction(law[k])
        for k in ("density", "stationarity", "ordinary", "perturbation", "score")
    )
    ordinary_blocks = sum(
        Fraction(b["value"]) for b in law["blocks"] if not b["second"]
    )
    root_blocks = sum(Fraction(b["value"]) for b in law["blocks"] if b["second"])
    if (
        ordinary_blocks != ordinary
        or root_blocks != root
        or density + gamma * station + ordinary + root != score
    ):
        raise ValueError(
            "A construction score does not match its signed block contributions"
        )
    return score, gamma * station, ordinary, root


def compare(study, ordinary_audit, augmented_audit, *, proofs=None):
    reports = []
    for arm, path in (("without-root", ordinary_audit), ("with-root", augmented_audit)):
        proof = proofs[arm] if proofs is not None else read_proof(study / arm)
        raw = path.read_bytes()
        report = json.loads(raw)
        if (
            report["certificate_sha256"] != proof["sha256"]
            or Fraction(report["target"]) != Fraction(proof["target"])
            or bool(proof["perturbation_squares"]) != (arm == "with-root")
        ):
            raise ValueError("Audit does not belong to the requested verified arm")
        reports.append((report, sha256(raw).hexdigest()))
    (base, base_digest), (aug, aug_digest) = reports
    if base["tests"].keys() != aug["tests"].keys():
        raise ValueError("Unmatched constructions")
    target_gap = Fraction(base["target"]) - Fraction(aug["target"])
    results = {}
    for name, a in base["tests"].items():
        b = aug["tests"][name]
        if any(
            a[k] != b[k]
            for k in (
                "colors",
                "color_samples",
                "host_masks",
                "density",
                "stationarity",
            )
        ):
            raise ValueError(
                "The two scores refer to different construction distributions"
            )
        x, s0, o0, r0 = contributions(a, Fraction(base["gamma"]))
        y, s1, o1, r1 = contributions(b, Fraction(aug["gamma"]))
        if r0 or x > Fraction(base["target"]) or y > Fraction(aug["target"]):
            raise ValueError("Invalid ordinary root contribution or averaged bound")
        if name == "turan" and (
            Fraction(a["density"]) != Fraction(5, 9)
            or Fraction(a["stationarity"])
            or min(x, y) < Fraction(5, 9)
        ):
            raise ValueError("Invalid balanced Turan test")
        results[name] = {
            "density": a["density"],
            "stationarity": a["stationarity"],
            "ordinary_score_minus_augmented_score": str(x - y),
            "stationarity_contribution_difference": str(s0 - s1),
            "ordinary_squares_difference": str(o0 - o1),
            "augmented_root_contribution": str(r1),
            "slack_difference": str(target_gap - (x - y)),
        }
    return {
        "without_root_audit_sha256": base_digest,
        "with_root_audit_sha256": aug_digest,
        "target_difference": str(target_gap),
        "constructions": results,
    }


def retention(study, ordinary_audit, augmented_audit):
    """Bound a common retained fraction of all ordinary Gram matrices."""
    proofs = {arm: read_proof(study / arm) for arm in ("without-root", "with-root")}
    matched = compare(study, ordinary_audit, augmented_audit, proofs=proofs)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "baseline-audit"))
    from blowups import colors_report, minors

    old, new = proofs["without-root"], proofs["with-root"]
    maximum = Fraction(old["maximum"])
    target = Fraction(new["target"])
    reports = json.loads(ordinary_audit.read_bytes())["tests"]
    laws = {}
    for name, row in reports.items():
        _, density, degree, kernel = colors_report(name, tuple(row["colors"]))
        if (
            density != Fraction(row["density"])
            or degree != Fraction(row["stationarity"])
            or kernel
            != [[Fraction(x) for x in line] for line in row["conditional_kernel"]]
        ):
            raise ValueError("The construction differs from its exact sampling data")
        if degree or min(minors(kernel)) < 0:
            continue
        score = Fraction(row["score"])
        ordinary = Fraction(row["ordinary"])
        if ordinary <= 0 or score != density + ordinary or score > maximum:
            raise ValueError(
                "The ordinary Gram expectation does not match the certified host scores"
            )
        laws[name] = {
            "density": str(density),
            "degree": str(degree),
            "minimum_kernel_principal_minor": str(min(minors(kernel))),
            "ordinary_expectation": str(ordinary),
            "fixed_gram_target_floor": str(score),
            "maximum_gain_from_additions": str(maximum - score),
            "common_retention_upper": str((target - density) / ordinary),
        }
    if not laws:
        raise ArithmeticError("No stationary PSD construction in the audit")
    best_gain = min(
        laws, key=lambda k: Fraction(laws[k]["maximum_gain_from_additions"])
    )
    best_retention = min(
        laws, key=lambda k: Fraction(laws[k]["common_retention_upper"])
    )
    return {
        "ordinary_certificate_sha256": old["sha256"],
        "augmented_certificate_sha256": new["sha256"],
        "ordinary_construction_audit_sha256": matched["without_root_audit_sha256"],
        "ordinary_exact_maximum": str(maximum),
        "target_to_reach": str(target),
        "auxiliary": "9/16",
        "stationary_laws": laws,
        "strongest_fixed_gram_law": best_gain,
        "maximum_gain_from_additions": laws[best_gain]["maximum_gain_from_additions"],
        "strongest_retention_law": best_retention,
        "common_retention_upper": laws[best_retention]["common_retention_upper"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "ordinary_audit", "augmented_audit"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--ordinary-retention",
        action="store_true",
        help="Bound the common fraction of the ordinary matrices that an augmented proof can retain.",
    )
    a = parser.parse_args()
    check = retention if a.ordinary_retention else compare
    print(json.dumps(check(a.study, a.ordinary_audit, a.augmented_audit), indent=2))
