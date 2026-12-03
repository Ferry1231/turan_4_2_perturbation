"""Bracket the mixing fraction that passes the four shifted root PSD tests."""

import argparse
import json
import sys
from fractions import Fraction
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_block_rescaling import degree_coefficient
from check_full_spectrum import certify_shift
from check_root_spectrum import moment_matrices, positive_leading_minors
from independent_verify import read_distribution


def stationary_endpoint(source, output):
    rows, weights, _, digest = read_distribution(source)
    mass = sum(weights)
    if mass <= 0 or min(weights) < 0:
        raise ValueError("Expected a nonnegative host law of positive total mass")
    law = {h: w / mass for (h, _), w in zip(rows, weights, strict=True) if w}
    degree = {h: degree_coefficient(h) for h in law}
    moment = sum(w * degree[h] for h, w in law.items())
    anchor = None
    fraction = Fraction(0)
    if moment:
        extreme = min(degree.values()) if moment > 0 else max(degree.values())
        if moment * extreme >= 0:
            raise ValueError("A support atom of opposite degree sign is required")
        anchor = min(h for h in degree if degree[h] == extreme)
        fraction = moment / (moment - extreme)
    fixed = {h: (1 - fraction) * w for h, w in law.items()}
    if anchor is not None:
        fixed[anchor] += fraction
    if sum(fixed.values()) != 1 or sum(fixed[h] * degree[h] for h in fixed) != 0:
        raise ArithmeticError("Exact normalization or degree repair failed")
    output.write_text(
        json.dumps([[h, str(fixed[h])] for h in sorted(fixed)], separators=(",", ":"))
        + "\n"
    )
    matrices, flags, denominator, repaired_digest = moment_matrices(
        output, Fraction(9, 16)
    )
    report = {
        "source_sha256": digest,
        "source_mass": str(mass),
        "normalized_degree": str(moment),
        "anchor": anchor,
        "anchor_fraction": str(fraction),
        "repaired_sha256": repaired_digest,
        "total_variation": str(sum(abs(fixed[h] - law[h]) for h in law) / 2),
    }
    return matrices, flags, denominator, report


def bracket(ordinary, augmented, bits):
    if bits < 1:
        raise ValueError("Choose a positive number of bisections")
    with TemporaryDirectory() as temp:
        left, flags, da, old = stationary_endpoint(
            ordinary, Path(temp) / "ordinary.json"
        )
        right, other_flags, db, new = stationary_endpoint(
            augmented, Path(temp) / "augmented.json"
        )
    if flags != other_flags:
        raise ArithmeticError("Incompatible root coordinates")
    shift = Fraction(1, 10**7)
    grid = 1 << bits
    common = lcm(da, db)

    def test(index):
        mix = Fraction(index, grid)
        a = (mix.denominator - mix.numerator) * (common // da)
        b = mix.numerator * (common // db)
        counts = {}
        # The test accepts exactly when every shifted block is positive definite.
        for root in flags:
            matrix = [
                [a * x + b * y for x, y in zip(lrow, rrow, strict=True)]
                for lrow, rrow in zip(left[root], right[root], strict=True)
            ]
            denominator = common * mix.denominator
            margin = certify_shift(matrix, denominator, shift)
            count = (
                len(matrix)
                if margin is not None
                else positive_leading_minors(matrix, denominator, shift)
            )
            counts[root] = count
            if count != len(matrix):
                return False, counts
        return True, counts

    lo, hi = 0, grid
    low_passes, low_minors = test(lo)
    high_passes, high_minors = test(hi)
    if low_passes or not high_passes:
        raise ValueError("The endpoint tests do not bracket a transition")
    # Affinity of the matrices and convexity of the PD cone make the passing
    # set an interval containing the right endpoint.
    while hi - lo > 1:
        mid = (lo + hi) // 2
        passes, minors = test(mid)
        if passes:
            hi, high_minors = mid, minors
        else:
            lo, low_minors = mid, minors
    return {
        "ordinary": old,
        "augmented": new,
        "auxiliary": "9/16",
        "spectral_tolerance": str(shift),
        "dimensions": {k: len(v) for k, v in flags.items()},
        "bisections": bits,
        "failing_augmented_fraction": str(Fraction(lo, grid)),
        "failing_leading_minors": low_minors,
        "passing_augmented_fraction": str(Fraction(hi, grid)),
        "passing_leading_minors": high_minors,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ordinary", type=Path)
    p.add_argument("augmented", type=Path)
    p.add_argument("--bits", type=int, default=12)
    args = p.parse_args()
    print(json.dumps(bracket(args.ordinary, args.augmented, args.bits), indent=2))
