"""Enclose the minimum certificate score surplus over all four-color deterministic blow-ups."""

import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
import json
from math import lcm
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from four_color_bounds import COLORS, EDGE_TYPES, basis_weight, certify, check_transform, exponents, load_surpluses


@lru_cache(None)
def ordered_plan(n):
    # In decreasing mass order, the parameter simplex has vertices uniform
    # on prefixes of lengths 1,...,n. Polarize the polynomial at these vertices.
    powers = exponents(n)
    index = {alpha: i for i, alpha in enumerate(powers)}
    denominator = lcm(*range(1, n+1))
    plan = []
    for alpha in powers:
        counts = {tuple(0 for _ in range(n)): 1}
        for size, repeat in enumerate(alpha, 1):
            for _ in range(repeat):
                updated = Counter()
                for beta, count in counts.items():
                    for j in range(size):
                        other = list(beta)
                        other[j] += 1
                        updated[tuple(other)] += count*(denominator//size)
                counts = updated
        assert sum(counts.values()) == denominator**7
        plan.append([(index[beta], count) for beta, count in counts.items()])
    check_transform(powers, plan, list(range(n, 0, -1)), list(range(1, n+1)), denominator**7)
    return plan, denominator**7


def chambers(code, coefficients):
    edges = {e for i, e in enumerate(EDGE_TYPES) if code >> i & 1}
    # Colors with the same link on every ordered color pair are interchangeable
    # in all three slots. Only the sum of their two masses affects the host law.
    signatures = [tuple(tuple(sorted((x, y, z))) in edges for y, z in combinations_with_replacement(COLORS, 2))
                  for x in COLORS]
    representatives = [i for i in COLORS if signatures.index(signatures[i]) == i]
    n = len(representatives)
    index = {alpha: k for k, alpha in enumerate(exponents(4))}
    plan, scale = ordered_plan(n)
    for order in permutations(representatives):
        old = []
        for alpha in exponents(n):
            full = [0]*4
            for i, a in zip(order, alpha):
                full[i] = a
            old.append(coefficients[index[tuple(full)]])
        yield n, [sum(old[i]*w for i, w in row) for row in plan], scale


def bound_surplus(report, profiles, scores, common):
    # On the face with color 3 absent this explicit legal template is the cyclic
    # Turan system. A small positive mass on color 3 tests the same face nearby.
    edges = {(0, 0, 2), (0, 1, 1), (0, 1, 2), (0, 2, 3),
             (0, 3, 3), (1, 1, 3), (1, 2, 2), (1, 2, 3)}
    code = sum(1 << EDGE_TYPES.index(e) for e in edges)

    def evaluate(weights):
        numerator = sum(basis_weight(alpha, weights)*scores[h]
                        for alpha, h in zip(exponents(4), profiles[code]))
        return F(numerator, common*sum(weights)**7)

    turan = evaluate([1, 1, 1, 0])
    high = 10**13
    nearby = evaluate([high-1, high, high, 1])
    upper = min(turan, nearby)
    margin = turan - F(1, 10**12)
    bound = None
    direct = ordered = count = leaves = max_depth = 0
    for template, masks in profiles.items():
        values = [margin.denominator*scores[h] - margin.numerator*common for h in masks]
        quick = certify(values, depth_limit=10)
        if quick is not None:
            direct += 1
            proofs = [(quick, 1)]
        else:
            ordered += 1
            proofs = []
            for n, restricted, scale in chambers(template, values):
                proof = certify(restricted, n, depth_limit=80)
                if proof is None:
                    raise ArithmeticError(f"Uncertified order chamber of template {template}")
                proofs.append((proof, scale))
                count += 1
        for (histogram, smallest), scale in proofs:
            lower = margin + smallest/(scale*margin.denominator*common)
            bound = lower if bound is None else min(bound, lower)
            leaves += sum(histogram.values())
            max_depth = max(max_depth, max(histogram))
    assert direct+ordered == report["color_orbits"] and 0 < bound <= upper <= turan
    assert turan-bound <= F(1, 10**12)
    return dict(report, direct_templates=direct, ordered_templates=ordered, ordered_chambers=count,
                certified_leaves=leaves, maximum_bisection_depth=max_depth, turan_surplus=str(turan),
                minimum_lower=str(bound), minimum_upper=str(upper), interval_width=str(upper-bound),
                turan_to_minimum_upper_gap=str(turan-upper), nearby_template=code,
                nearby_integer_masses=[high-1, high, high, 1], nearby_surplus=str(nearby))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    print(json.dumps(bound_surplus(*load_surpluses(a.certificate, a.workers)), indent=2))
