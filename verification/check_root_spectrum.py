"""Certify lower eigenvalue bounds for the four rational perturbation moments."""

import argparse
import json
import sys
from fractions import Fraction
from itertools import combinations, permutations
from math import factorial, gcd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_rayleigh import read_distribution
from independent_verify import projection, triples


def moment_matrices(distribution, auxiliary):
    rows, weights, denominator, digest = read_distribution(distribution)
    # The labelled five-vertex flag has a four-vertex root and one free vertex.
    edges5, edges7 = triples(5), triples(7)
    root_mask = projection([edges5.index(edge) for edge in triples(4)])
    forbidden = [
        sum(1 << edges5.index(e) for e in combinations(q, 3))
        for q in combinations(range(5), 4)
    ]
    flags = {sigma: [] for sigma in (0, 1, 3, 7)}
    index = {}
    for mask in range(1 << len(edges5)):
        sigma = root_mask(mask)
        if sigma in flags and all(mask & f != f for f in forbidden):
            index[mask] = (sigma, len(flags[sigma]))
            flags[sigma].append(mask)
    if list(map(len, flags.values())) != [64, 56, 50, 45]:
        raise ArithmeticError("Four-root flag enumeration failed")
    matrices = {s: [[0] * len(f) for _ in f] for s, f in flags.items()}
    plans = []
    for root in permutations(range(7), 4):
        rest = sorted(set(range(7)) - set(root))
        maps = [
            projection(
                [edges7.index(tuple(sorted(vertices[i] for i in e))) for e in edges5]
            )
            for vertices in (root + (x,) for x in rest)
        ]
        plans.append((maps, 1 << edges7.index(tuple(rest))))
    a, b = auxiliary.as_integer_ratio()
    for (mask, _), mass in zip(rows, weights):
        unit = mass.numerator * (denominator // mass.denominator)
        for maps, outside in plans:
            first = index.get(maps[0](mask))
            if first is None:
                continue
            sigma, x = first
            y, z = (index[m(mask)][1] for m in maps[1:])
            t = unit * (a - b * bool(mask & outside))
            matrix = matrices[sigma]
            # Six ordered choices of distinct X,Y, including multiplicities
            # when two or three free vertices induce the same flag.
            for i, j in ((x, y), (y, x), (x, z), (z, x), (y, z), (z, y)):
                matrix[i][j] += t
    return matrices, flags, denominator * b * factorial(7), digest


def positive_leading_minors(matrix, denominator, shift):
    p, q = shift.as_integer_ratio()
    a = [
        [q * t + (denominator * p if i == j else 0) for j, t in enumerate(row)]
        for i, row in enumerate(matrix)
    ]
    scale = gcd(*(gcd(*row) for row in a))
    if scale > 1:
        a = [[v // scale for v in row] for row in a]
    previous = 1
    # Symmetric Bareiss elimination. The pivot at k is the leading
    # principal minor of order k+1 of the integer matrix before elimination.
    for k, row in enumerate(a):
        pivot = row[k]
        if pivot <= 0:
            return k
        for i in range(k + 1, len(a)):
            work = a[i]
            for j in range(i, len(a)):
                work[j], remainder = divmod(pivot * work[j] - row[i] * row[j], previous)
                if remainder:
                    raise ArithmeticError("Inexact fraction-free elimination")
        previous = pivot
    return len(a)


def check(path, auxiliary, shift):
    matrices, flags, denominator, digest = moment_matrices(path, auxiliary)
    checks = []
    for sigma, matrix in matrices.items():
        count = positive_leading_minors(matrix, denominator, shift)
        checks.append(
            {
                "root_mask": sigma,
                "dimension": len(flags[sigma]),
                "positive_leading_minors": count,
            }
        )
    return {
        "distribution_sha256": digest,
        "auxiliary": str(auxiliary),
        "strict_lower_bound": str(-shift),
        "blocks": checks,
        "all_above_bound": all(
            b["dimension"] == b["positive_leading_minors"] for b in checks
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", type=Path)
    parser.add_argument("--shift", type=Fraction, default=Fraction(1, 10**7))
    parser.add_argument("--auxiliary", type=Fraction, default=Fraction(9, 16))
    args = parser.parse_args()
    result = check(args.distribution, args.auxiliary, args.shift)
    print(json.dumps(result, indent=2))
    if not result["all_above_bound"]:
        raise SystemExit(1)
