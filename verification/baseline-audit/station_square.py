"""Check the signed degree-square identity and its direct Gram representations."""

from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import factorial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import independent_verify as verifier


@lru_cache(None)
def triples(n):
    return list(combinations(range(n), 3))


def project(host, n, vertices):
    return sum(((host >> triples(n).index(tuple(sorted(t)))) & 1) << j
               for j, t in enumerate(combinations(vertices, 3)))


def degree_difference(flag):
    return ((flag >> 2) & 1) - ((flag >> 3) & 1)


def check_identity(block):
    # The first two roles are roots. Use ordered private pairs on each side.
    basis = triples(7)
    terms = Counter()
    for r, s, a, b, c, d, _ in permutations(range(7)):
        for x, vx in ((r, 1), (s, -1)):
            for y, vy in ((r, 1), (s, -1)):
                i = basis.index(tuple(sorted((x, a, b))))
                j = basis.index(tuple(sorted((y, c, d))))
                terms[min(i, j), max(i, j)] += vx*vy
    for i, j in combinations(range(35), 2):
        intersection = len(set(basis[i]) & set(basis[j]))
        expected = {0: F(3, 70), 1: -F(3, 315), 2: F(0)}[intersection]
        assert -F(3, 2)*F(terms[i, j], factorial(7)) == expected
    # A separate probe tests the implemented host scorer. Both sides are of
    # degree at most two, so equality on masks of weight at most two implies
    # equality as multilinear polynomials on all 35 indicator variables.
    probe = dict(den=1, aux=[9, 16], target=[1, 1], stationarity=2,
                 blocks=[dict(block, terms=[[3, [degree_difference(f) for f in block["flags"]]]])])
    verifier.validate(probe)
    verifier.DEN, verifier.STATION, verifier.FIXED_ABLATION = 1, 2, False
    verifier.T7 = basis
    verifier.DIS, verifier.ONE = ([sum(1 << j for j in range(i) if len(set(t) & set(basis[j])) == k)
                                   for i, t in enumerate(basis)] for k in (0, 1))
    verifier.COMMON, verifier.PLANS, verifier.TABLES = verifier.build(probe)
    checked = 0
    for order in range(3):
        for indices in combinations(range(35), order):
            value, _ = verifier.score(sum(1 << i for i in indices))
            assert F(value, verifier.COMMON) == F(order, 35)
            checked += 1
    return checked


def diagonal(cert, S, flag):
    size = S+2
    sources = [b for b in cert["blocks"] if b["s"] <= S and b["l"]-b["s"] <= 2]
    total = direction_square = F(0)
    families = set()
    for perm in permutations(range(S)):
        h = project(flag, size, perm + (S, S+1))
        direction_square += degree_difference(project(h, size, (0, 1, S, S+1)))**2
        for b in sources:
            s, l = b["s"], b["l"]
            if (S == 2 and (s, l) != (2, 4)) or project(h, size, tuple(range(s))) != b["root"]:
                continue
            families.add((s, l))
            index = {f: i for i, f in enumerate(b["flags"])}
            indices = []
            for private in combinations((S, S+1), l-s):
                code = min(project(h, size, tuple(range(s)) + u) for u in permutations(private))
                indices.append(index[code])
            assert indices
            for weight, vector in b["terms"]:
                coordinate = sum(vector[i] for i in indices)
                total += F(weight * coordinate**2,
                           cert["den"] * (len(indices)*max(map(abs, vector)))**2)
    total /= factorial(S)
    direction_square /= factorial(S)
    gamma = F(cert["stationarity"], cert["den"])
    residual = total - F(3, 2)*gamma*direction_square
    assert direction_square > 0 and residual < 0
    return dict(root_size=S, flag_size=size, root=project(flag, size, tuple(range(S))),
                flag=flag, nonzero_source_families=sorted(families),
                ordinary_diagonal=str(total), degree_square_diagonal=str(direction_square),
                corrected_diagonal=str(residual), maximum_multiplier_from_this_diagonal=str(2*total/(3*direction_square)))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    path = Path(sys.argv[1])
    raw = path.read_bytes()
    cert = json.loads(raw)
    assert all(b["second"] is False for b in cert["blocks"])
    block, = [b for b in cert["blocks"] if (b["s"], b["l"]) == (2, 4)]
    print(json.dumps(dict(certificate_sha256=sha256(raw).hexdigest(),
                         stationarity_multiplier=str(F(cert["stationarity"], cert["den"])),
                         square_coefficient="-3/2", verifier_polynomial_probes=check_identity(block),
                         corrected_diagonals=[diagonal(cert, 2, 4), diagonal(cert, 3, 280), diagonal(cert, 3, 257)]),
                     indent=2))
