"""Check feasibility residuals of a rational host distribution against an audited upper bound."""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import read_proof_files

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from check_full_spectrum import check as check_spectrum
from independent_verify import read_distribution, triples


def audit(
    distribution, certificate, log, tolerance, with_root, workers, pairing_log=None,
    *, enforce_stationarity=True
):
    proof = read_proof_files(certificate, log)
    cert = json.loads(certificate.read_bytes())
    if cert["aux"] != [9, 16] or (proof["perturbation_squares"] and not with_root):
        raise ValueError("Certificate and requested model do not match")
    if not enforce_stationarity and cert["stationarity"] != 0:
        raise ValueError("A station-free audit requires zero degree multiplier")

    rows, weights, denominator, digest = read_distribution(distribution)
    edges = triples(7)
    pair_masks = [
        [
            sum(1 << j for j in range(i) if len(set(e) & set(edges[j])) == common)
            for i, e in enumerate(edges)
        ]
        for common in (0, 1)
    ]
    edge_sum = station_sum = 0
    for (mask, _), weight in zip(rows, weights):
        mass = weight.numerator * (denominator // weight.denominator)
        edge_sum += mass * mask.bit_count()
        pairs0, pairs1 = [
            sum(
                (mask & other).bit_count()
                for i, other in enumerate(family)
                if mask >> i & 1
            )
            for family in pair_masks
        ]
        station_sum += mass * (9 * pairs0 - 2 * pairs1)
    density = Fraction(edge_sum, 35 * denominator)
    raw_stationarity = Fraction(station_sum, 210 * denominator)
    residuals = {
        "probability_sum": abs(sum(weights) - 1),
        "negative_mass": max(0, -min(weights)),
        **({"stationarity": abs(raw_stationarity)} if enforce_stationarity else {}),
        "certificate_maximum_minus_density_abs": abs(
            Fraction(proof["maximum"]) - density
        ),
        "published_target_minus_density_abs": abs(Fraction(proof["target"]) - density),
    }
    if pairing_log is not None:
        text = pairing_log.read_text()
        pairing = json.loads(text[text.index("{") :])
        if (
            pairing["distribution_sha256"] != digest
            or pairing["certificate_sha256"] != proof["sha256"]
            or Fraction(pairing["target"]) != Fraction(proof["target"])
            or Fraction(pairing["density"]) != density
            or pairing["support"] != len(weights)
            or Fraction(pairing["total_mass"]) != sum(weights)
            or Fraction(pairing["minimum_mass"]) != min(weights)
        ):
            raise ValueError(
                "Pairing log does not match the audited certificate and distribution"
            )
        block_fields = ("s", "l", "root", "second")
        keys = lambda blocks: [tuple(b[f] for f in block_fields) for b in blocks]
        if sorted(keys(pairing["block_pairings"])) != sorted(keys(cert["blocks"])):
            raise ValueError("Pairing log contains different certificate blocks")
        values = [Fraction(b["value"]) for b in pairing["block_pairings"]]
        total = sum(map(abs, values))
        slack = Fraction(pairing["average_host_slack"])
        degree = Fraction(cert["stationarity"], cert["den"]) * raw_stationarity
        perturbation = sum(x for x, b in zip(values, pairing["block_pairings"]) if b["second"])
        if (total != Fraction(pairing["sum_absolute_block_pairings"])
                or degree != Fraction(pairing["stationarity_contribution"])
                or perturbation != Fraction(pairing["perturbation_square_contribution"])
                or sum(values) - perturbation != Fraction(pairing["ordinary_square_contribution"])
                or slack + sum(values) + degree != sum(weights) * Fraction(proof["target"]) - density):
            raise ArithmeticError("Inconsistent exact complementarity decomposition")
        residuals.update(
            average_host_slack=abs(slack), sum_absolute_block_pairings=total
        )
    spectrum = check_spectrum(distribution, tolerance, with_root, workers)
    if spectrum["distribution_sha256"] != digest:
        raise ArithmeticError("Distribution changed during audit")
    return {
        "certificate_sha256": proof["sha256"],
        "distribution_sha256": digest,
        "certificate_maximum": proof["maximum"],
        "published_target": proof["target"],
        "density": str(density),
        **({} if enforce_stationarity else {"degree_equality_enforced": False, "raw_degree_moment": str(raw_stationarity)}),
        "tolerance": str(tolerance),
        "scalar_residuals": {k: str(v) for k, v in residuals.items()},
        "spectrum": spectrum,
        "within_tolerance": all(v < tolerance for v in residuals.values())
        and spectrum["all_above_bound"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", type=Path)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("verification_log", type=Path)
    parser.add_argument("--tolerance", type=Fraction, default=Fraction(1, 10**7))
    parser.add_argument("--without-perturbation", action="store_true")
    parser.add_argument("--without-stationarity", action="store_true", help="Record the raw degree moment as a diagnostic in a station-free model.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--pairing-log",
        type=Path,
        help="Also check exact host and block complementarity.",
    )
    args = parser.parse_args()
    result = audit(
        args.distribution,
        args.certificate,
        args.verification_log,
        args.tolerance,
        not args.without_perturbation,
        args.workers,
        args.pairing_log,
        enforce_stationarity=not args.without_stationarity,
    )
    print(json.dumps(result, indent=2))
    if not result["within_tolerance"]:
        raise SystemExit(1)
