"""Locate the least seven-vertex moment eigenvalue in an invariant root subspace."""

import argparse
import json
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

from check_full_spectrum import FAMILIES, certify_shift, check_family, family_matrices
from check_rayleigh import check as check_rayleigh
from independent_verify import read_distribution, root_maps


def complement_margin(matrix, denominator, shift, moves):
    n = len(matrix)
    if any(
        matrix[i][j] != matrix[p[i]][p[j]]
        for p in moves
        for i in range(n)
        for j in range(i + 1)
    ):
        raise ArithmeticError("Root permutations do not preserve the moment matrix")

    # In each orbit with representative r, the columns e_i-e_r, i != r,
    # form a basis of the orthogonal complement of the invariant vectors.
    references = [min(p[i] for p in moves) for i in range(n)]
    basis = [(i, r) for i, r in enumerate(references) if i != r]
    reduced = []
    for i, r in basis:
        row = []
        for j, s in basis:
            cross = matrix[i][j] - matrix[r][j] - matrix[i][s] + matrix[r][s]
            # Q^t Q has entries [i=j] + [r=s]. certify_shift subsequently
            # adds shift I, so here add only shift times Q^t Q - I.
            row.append(
                shift.denominator * cross + denominator * shift.numerator * int(r == s)
            )
        reduced.append(row)
    margin = certify_shift(reduced, denominator * shift.denominator, shift)
    return len(basis), margin


def check(distribution, ray_path, shift, with_root, workers):
    if workers < 1 or shift <= 0:
        raise ValueError("Expected a positive worker count and spectral shift")
    ray = json.loads(ray_path.read_bytes())
    if (ray["s"], ray["l"], ray["second"]) != (3, 5, False):
        raise ValueError("Expected an ordinary three-root five-vertex block")
    audit = check_rayleigh(distribution, ray_path)
    if Fraction(audit["rayleigh_quotient"]) >= -shift:
        raise ArithmeticError("The proposed invariant ray does not cross the threshold")
    rows, weights, denominator, digest = read_distribution(distribution)
    if digest != audit["distribution_sha256"]:
        raise ValueError("The Rayleigh quotient is for a different distribution")
    masses = [
        (row[0], w.numerator * (denominator // w.denominator))
        for row, w in zip(rows, weights)
    ]
    families = [(s, size, False) for s, size in FAMILIES if (s, size) != (3, 5)]
    if with_root:
        families.append((4, 5, True))
    jobs = [(*family, masses, denominator, shift) for family in families]
    with Pool(min(workers, len(jobs))) as pool:
        other = [row for family in pool.map(check_family, jobs) for row in family]

    component = None
    for b, matrix, divisor in family_matrices(3, 5, masses, denominator, False):
        if b["root"] == ray["root"]:
            if b["flags"] != ray["flags"]:
                raise ValueError("Ray coordinates disagree with the full flag basis")
            _, moves = root_maps(b)
            v = ray["vector"]
            if len(moves) != 6 or any(
                v[i] != v[p[i]] for p in moves for i in range(len(v))
            ):
                raise ValueError("Ray is not invariant under every root permutation")
            dimension, margin = complement_margin(matrix, divisor, shift, moves)
            if margin is None:
                raise ArithmeticError(
                    "The complementary subspace failed its matrix test"
                )
            component = {
                "root_mask": b["root"],
                "flag_dimension": len(v),
                "invariant_dimension": len(v) - dimension,
                "complement_dimension": dimension,
                "positive_residual_margin": str(margin),
            }
        else:
            margin = certify_shift(matrix, divisor, shift)
            other.append(
                {
                    "root_size": 3,
                    "flag_size": 5,
                    "root_mask": b["root"],
                    "perturbation": False,
                    "dimension": len(matrix),
                    "positive_residual_margin": str(margin)
                    if margin is not None
                    else None,
                }
            )
    if component is None or len(other) != (38 if with_root else 34):
        raise ArithmeticError(
            "The spectral comparison does not cover every other block"
        )
    if any(b["positive_residual_margin"] is None for b in other):
        raise ArithmeticError("Another moment block failed its matrix test")
    return {
        "distribution_sha256": digest,
        "invariant_ray": audit,
        "complement_and_other_blocks_strictly_above": str(-shift),
        "selected_block": component,
        "other_blocks": other,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("distribution", type=Path)
    p.add_argument("ray", type=Path)
    p.add_argument("--shift", type=Fraction, required=True)
    p.add_argument("--without-perturbation", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    print(
        json.dumps(
            check(
                args.distribution,
                args.ray,
                args.shift,
                not args.without_perturbation,
                args.workers,
            ),
            indent=2,
        )
    )
