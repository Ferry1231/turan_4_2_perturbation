"""Prove a four-root obstruction in degree-regular thinnings approaching density 5/9."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
import json
from math import factorial, gcd, prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_full_spectrum import family_matrices

COLORS = range(6)
FACES = list(combinations(range(4), 3))
PAIRS = list(combinations(range(4), 2))


def edge_weights(d):
    weights = {}
    for xyz in product(COLORS, repeat=3):
        base = [x//2 for x in xyz]
        allowed = len(set(base)) == 3 or any(base.count(i) == 2 and (i+1) % 3 in base for i in base)
        different_signs = len({x % 2 for x in xyz}) > 1
        weights[xyz] = d - int(different_signs) if allowed else 0
    degrees = {Fraction(sum(weights[x, y, z] for y, z in product(COLORS, repeat=2)), 36*d) for x in COLORS}
    assert degrees == {Fraction(5, 9) * (1-Fraction(3, 4*d))}
    return weights


def profiles(t, x, weights, d, enumerate_patterns):
    p = [weights[t[i], t[j], x] for i, j in PAIRS]
    if enumerate_patterns:
        sums = [0]*3
        for pattern in product(range(2), repeat=6):
            k = sum(pattern[3:])
            if k and not any(pattern[:3]):
                sums[k-1] += prod(v if bit else d-v for v, bit in zip(p, pattern))
        return sums
    # The private vertex makes no edge with the root center and a leaf.
    absent = prod(d-v for v in p[:3])
    a, b, c = p[3:]
    one = a*(d-b)*(d-c) + (d-a)*b*(d-c) + (d-a)*(d-b)*c
    two = a*b*(d-c) + a*(d-b)*c + (d-a)*b*c
    return [absent*one, absent*two, absent*a*b*c]


def form(d, full=False):
    weights = edge_weights(d)
    kernel = [[54*d - 16*sum(weights[x, y, z] for z in COLORS) for y in COLORS] for x in COLORS]
    matrix = [[0]*3 for _ in range(3)]
    # A simultaneous rotation of the base colors and a global sign flip
    # act transitively on the first root color and preserve all probabilities.
    first = COLORS if full else (0,)
    for t in product(first, COLORS, COLORS, COLORS):
        a, b, c, opposite = [weights[tuple(t[i] for i in f)] for f in FACES]
        root = a*b*c*(d-opposite)
        if root:
            p = [profiles(t, x, weights, d, full) for x in COLORS]
            for i in range(3):
                for j in range(i, 3):
                    matrix[i][j] += root * sum(p[x][i]*kernel[x][y]*p[y][j] for x, y in product(COLORS, repeat=2))
                    matrix[j][i] = matrix[i][j]
    denominator = len(first)*216*d**4 * (6*d**6)**2 * (96*d)
    return matrix, denominator


def determinant(matrix):
    (a, b, c), (_, d, e), (_, _, f) = matrix
    return a*d*f + 2*b*c*e - a*e*e - d*c*c - f*b*b


def check_host_normalization():
    # At d=1 the thinning is deterministic. Enumerate its seven-vertex host
    # law, build the full physical moment block and then project that block.
    weights = edge_weights(1)
    masses = Counter()
    for colors in combinations_with_replacement(COLORS, 7):
        mask = sum(weights[edge] << i for i, edge in enumerate(combinations(colors, 3)))
        masses[mask] += factorial(7) // prod(factorial(count) for count in Counter(colors).values())
    assert sum(masses.values()) == 6**7
    blocks = family_matrices(4, 5, list(masses.items()), 6**7, True)
    block, matrix, denominator = next(item for item in blocks if item[0]["root"] == 7)
    triples = list(combinations(range(5), 3))
    groups = [[], [], []]
    for i, flag in enumerate(block["flags"]):
        links = [(flag >> triples.index((a, b, 4))) & 1 for a, b in PAIRS]
        count = sum(links[3:])
        if count and not any(links[:3]):
            groups[count-1].append(i)
    expected, scale = form(1)
    for i, j in product(range(3), repeat=2):
        total = sum(matrix[a][b] for a in groups[i] for b in groups[j])
        assert total*scale == expected[i][j]*denominator
    return len(masses)


def run():
    host_masks = check_host_normalization()
    # Each numerator entry has degree at most 4+6+6+1 in d. The
    # determinant is consequently a polynomial of degree at most 51.
    values = [determinant(form(d)[0]) for d in range(9, 61)]
    coefficients = [Fraction()]*52
    basis = [Fraction(1)]
    while values:
        # Convert the Newton series at 9 to ordinary powers of x = d-9.
        k = len(basis)-1
        for i, b in enumerate(basis):
            coefficients[i] += values[0]*b
        basis = [(a-k*b)/(k+1) for a, b in zip([Fraction()]+basis, basis+[Fraction()])]
        values = [b-a for a, b in zip(values, values[1:])]
    assert all(c.denominator == 1 for c in coefficients)
    coefficients = [int(c) for c in coefficients]
    assert coefficients[0] < 0 and max(coefficients) <= 0
    d = 10**6
    matrix, den = form(d)
    assert sum(c*(d-9)**i for i, c in enumerate(coefficients)) == determinant(matrix)
    direct, direct_den = form(d, full=True)
    assert all(a*direct_den == b*den for r, s in zip(matrix, direct) for a, b in zip(r, s))
    (a, b, c), (_, e, f), _ = matrix
    v = [b*f-c*e, b*c-a*f, a*e-b*b]
    common = gcd(*v)
    v = [k//common for k in v]
    score = Fraction(sum(v[i]*matrix[i][j]*v[j] for i, j in product(range(3), repeat=2)), den*max(map(abs, v))**2)
    assert score < 0
    return dict(labelled_root_mask=7, basis_leaf_pair_counts=[1, 2, 3], minimum_real_parameter=9,
                deterministic_endpoint_host_masks=host_masks, physical_matrix_entries_matched=9,
                degree_upper_bound=51, determinant_coefficients_in_d_minus_9=coefficients,
                example_parameter=d, density=str(Fraction(5, 9)*(1-Fraction(3, 4*d))),
                stationarity="0", direction=v, normalized_four_root_pairing=str(score))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    print(json.dumps(run(), indent=2))
