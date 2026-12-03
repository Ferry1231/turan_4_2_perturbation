"""A regular tetrahedron-free blow-up separated by a single four-root direction."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
import json
from math import factorial, prod
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import independent_verify as verifier


def edge(a, b, c):
    return len({a, b, c}) == 3 and a//3 == b//3 == c//3


def mask(colors):
    return sum(1 << i for i, triple in enumerate(combinations(colors, 3)) if edge(*triple))


def direction(root, x):
    return 1 if any(edge(a, b, x) for a, b in combinations(root, 2)) else -1


def run():
    colors = range(6)
    assert all(not all(edge(*e) for e in combinations(q, 3)) for q in product(colors, repeat=4))
    density = F(sum(edge(*e) for e in product(colors, repeat=3)), 6**3)
    assert all(F(sum(edge(x, y, z) for y, z in product(colors, repeat=2)), 36) == density for x in colors)
    root_type = 3
    roots = [r for r in product(colors, repeat=4) if mask(r) == root_type]
    root_mass = F(len(roots), 6**4)
    assert root_mass == F(1, 108) and density == F(1, 18)
    for r in roots:
        g = [direction(r, x) for x in colors]
        assert sum(g) == 0 and all(g[x] == (1 if x//3 == r[0]//3 else -1) for x in colors)
        second = sum(g[x]*g[y]*edge(x, y, z) for x, y, z in product(colors, repeat=3))
        assert F(second, 6**3) == density
    # The perturbed density is a polynomial in t, computed in the monomial basis.
    coefficients = [0]*4
    for xyz in product(colors, repeat=3):
        if edge(*xyz):
            signs = [1 if x//3 == 0 else -1 for x in xyz]
            for i in range(4):
                coefficients[i] += sum(prod(c) for c in combinations(signs, i))
    polynomial = [F(v, 6**3) for v in coefficients]
    assert polynomial == [density, 0, 3*density, 0]
    # A five-vertex flag with its last vertex in no incident edge receives -1.
    triples = list(combinations(range(5), 3))
    forbidden = [sum(1 << triples.index(e) for e in combinations(q, 3)) for q in combinations(range(5), 4)]
    prefix = [triples.index(e) for e in combinations(range(4), 3)]
    extensions = sum(1 << i for i, e in enumerate(triples) if 4 in e)
    flags = [h for h in range(1024) if all(h & f != f for f in forbidden)
             and sum(((h >> pos) & 1) << j for j, pos in enumerate(prefix)) == root_type]
    block = dict(s=4, l=5, root=root_type, second=True, flags=flags,
                 terms=[[1, [1 if h & extensions else -1 for h in flags]]])
    # A test functional. Only its pairings on the specified distribution are used.
    probe = dict(den=1, stationarity=1, aux=[9, 16], target=[1, 1], blocks=[block])
    verifier.validate(probe)
    verifier.T7 = list(combinations(range(7), 3))
    verifier.DIS, verifier.ONE = ([sum(1 << j for j in range(i) if len(set(e) & set(verifier.T7[j])) == k)
                                  for i, e in enumerate(verifier.T7)] for k in (0, 1))
    verifier.STATION = verifier.DEN = 1
    verifier.FIXED_ABLATION = True
    verifier.COMMON, verifier.PLANS, verifier.TABLES = verifier.build(probe)
    counts = Counter()
    for sample in combinations_with_replacement(colors, 7):
        counts[mask(sample)] += factorial(7) // prod(factorial(c) for c in Counter(sample).values())
    assert sum(counts.values()) == 6**7
    with TemporaryDirectory() as tmp:
        distribution = Path(tmp) / "distribution.json"
        distribution.write_text(json.dumps([[h, str(F(n, 6**7))] for h, n in sorted(counts.items())]))
        pair = verifier.distribution_pairing(distribution, F(1), probe)
    value = F(pair["perturbation_square_contribution"])
    assert (F(pair["total_mass"]) == 1 and F(pair["density"]) == density
            and F(pair["stationarity_contribution"]) == 0 and value == -root_mass*density)
    return dict(color_classes=6, sampled_ordered_color_lists=6**7, density=str(density),
                stationarity=pair["stationarity_contribution"], labelled_root_mask=root_type,
                root_probability=str(root_mass), direction_mean_given_root="0",
                conditional_quadratic_form=str(-density), exact_seven_host_pairing=str(value),
                perturbed_density_coefficients=[str(c) for c in polynomial])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    print(json.dumps(run(), indent=2))
