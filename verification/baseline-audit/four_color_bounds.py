"""Check a uniform score margin on every deterministic four-color tetrahedron-free blow-up."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, permutations, product
import json
from math import comb, factorial, prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import independent_verify as verifier

COLORS = range(4)
SAMPLES = list(combinations_with_replacement(COLORS, 7))
POWERS = [tuple(s.count(c) for c in COLORS) for s in SAMPLES]
EDGE_TYPES = [e for e in combinations_with_replacement(COLORS, 3) if len(set(e)) > 1]


@lru_cache(None)
def exponents(n):
    return [tuple(s.count(i) for i in range(n)) for s in combinations_with_replacement(range(n), 7)]


def basis_weight(alpha, weights):
    return (factorial(7) // prod(factorial(k) for k in alpha)
            * prod(w**k for w, k in zip(weights, alpha)))


def check_transform(powers, plan, source_weights, target_weights, scale):
    # Check the transformation on every single Bernstein basis polynomial,
    # evaluated at a nonsymmetric rational point with denominators cleared.
    observed = [0]*len(powers)
    for alpha, row in zip(powers, plan):
        mass = basis_weight(alpha, target_weights)
        for k, multiplicity in row:
            observed[k] += mass*multiplicity
    assert observed == [scale*basis_weight(alpha, source_weights) for alpha in powers]


def templates():
    forbidden = set()
    for seq in combinations_with_replacement(COLORS, 4):
        faces = set(combinations(seq, 3))
        if faces.issubset(EDGE_TYPES):
            forbidden.add(sum(1 << EDGE_TYPES.index(e) for e in faces))
    moves = [[1 << EDGE_TYPES.index(tuple(sorted(p[x] for x in e))) for e in EDGE_TYPES]
             for p in permutations(COLORS)]
    seen, representatives = set(), []
    for code in range(1 << len(EDGE_TYPES)):
        if code in seen or any(code & f == f for f in forbidden):
            continue
        edges = [i for i in range(len(EDGE_TYPES)) if code >> i & 1]
        seen.update(sum(move[i] for i in edges) for move in moves)
        representatives.append(code)
    # Count labelled templates again by choosing at most one of iij and ijj
    # for each pair, then enumerating the permitted rainbow triples.
    labelled = 0
    for choices in product(range(3), repeat=6):
        arcs = {(i, j) if k == 1 else (j, i)
                for (i, j), k in zip(combinations(COLORS, 2), choices) if k}
        permitted = sum(not any(all((i, j) in arcs for j in face if i != j) for i in face)
                        for face in combinations(COLORS, 3))
        labelled += (1 << permitted) - int(permitted == 4)
    assert labelled == len(seen)
    return representatives, len(seen)


def host_profiles(representatives):
    lookup = {}
    for edge in EDGE_TYPES:
        lookup[edge] = [sum(1 << i for i, t in enumerate(combinations(s, 3)) if t == edge)
                        for s in SAMPLES]
    result = {}
    for code in representatives:
        masks = [0]*len(SAMPLES)
        for i, edge in enumerate(EDGE_TYPES):
            if code >> i & 1:
                masks = [a | b for a, b in zip(masks, lookup[edge])]
        result[code] = masks
    return result


@lru_cache(None)
def midpoint_coefficients(i, j, n):
    # One vertex of a tetrahedral parameter simplex is replaced by the
    # midpoint of vertices i and j. Expand each affected Bernstein argument.
    powers = exponents(n)
    index = {alpha: k for k, alpha in enumerate(powers)}
    plan = []
    for alpha in powers:
        row = []
        for t in range(alpha[i]+1):
            other = list(alpha)
            other[i] -= t
            other[j] += t
            row.append((index[tuple(other)], (1 << (7-alpha[i]))*comb(alpha[i], t)))
        plan.append(row)
    target = list(range(1, n+1))
    source = [2*w for w in target]
    source[i] -= target[i]
    source[j] += target[i]
    check_transform(powers, plan, source, target, 1)
    return plan


def certify(coefficients, n=4, depth_limit=60):
    colors = range(n)
    powers = exponents(n)
    pure = [i for i, alpha in enumerate(powers) if max(alpha) == 7]
    vertices = tuple(tuple(int(i == j) for j in colors) for i in colors)
    stack = [(vertices, coefficients, 0)]
    leaves = Counter()
    weakest = None
    while stack:
        vertices, values, depth = stack.pop()
        minimum = min(values)
        if minimum >= 0:
            bound = Fraction(minimum, 1 << (7*depth))
            weakest = bound if weakest is None else min(weakest, bound)
            leaves[depth] += 1
            continue
        if min(values[i] for i in pure) < 0:
            raise ArithmeticError(f"Score margin fails at a tested simplex vertex: {vertices}, depth {depth}")
        if depth >= depth_limit:
            return None
        i, j = max(combinations(colors, 2), key=lambda pair: sum(
            (x-y)**2 for x, y in zip(vertices[pair[0]], vertices[pair[1]])))
        for a, b in ((i, j), (j, i)):
            child = [tuple(2*x for x in v) for v in vertices]
            child[a] = tuple(x+y for x, y in zip(vertices[a], vertices[b]))
            child_values = [sum(mult*values[k] for k, mult in row) for row in midpoint_coefficients(a, b, n)]
            stack.append((child, child_values, depth+1))
    assert sum(Fraction(count, 1 << depth) for depth, count in leaves.items()) == 1
    return leaves, weakest


def prepare_scorer(cert, workers):
    verifier.validate(cert)
    verifier.DEN = cert["den"]
    verifier.STATION = cert["stationarity"]
    verifier.FIXED_ABLATION = False
    verifier.T7 = triples = list(combinations(range(7), 3))
    verifier.DIS, verifier.ONE = ([sum(1 << j for j in range(i) if len(set(t) & set(triples[j])) == k)
                                   for i, t in enumerate(triples)] for k in (0, 1))
    verifier.COMMON, verifier.PLANS, verifier.TABLES = verifier.build(cert, workers)


def load_surpluses(path, workers):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    cert = json.loads(raw)
    prepare_scorer(cert, workers)
    reps, labelled_count = templates()
    profiles = host_profiles(reps)
    masks = sorted(set().union(*profiles.values()))
    target = Fraction(*cert["target"])
    common = verifier.COMMON
    assert common % 35 == 0
    scores = {}
    row_digest = sha256()
    for h in masks:
        value, _ = verifier.score(h)
        if value*target.denominator > common*target.numerator:
            raise ArithmeticError("A host exceeds the verified target")
        scores[h] = value - h.bit_count()*(common//35)
        row_digest.update(f"{h} {value} {common}\n".encode())
    return (dict(certificate_sha256=digest, labelled_templates=labelled_count,
                 color_orbits=len(reps), seven_color_multisets=len(SAMPLES),
                 distinct_labelled_host_masks=len(masks), host_score_sha256=row_digest.hexdigest()),
            profiles, scores, common)


def run(path, workers):
    report, profiles, scores, common = load_surpluses(path, workers)
    margin = Fraction(1, 1000)
    counts = Counter()
    lower = None
    for masks in profiles.values():
        coeff = [margin.denominator*scores[h] - common*margin.numerator for h in masks]
        proof = certify(coeff)
        if proof is None:
            raise ArithmeticError("Subdivision did not certify this template")
        leaves, bound = proof
        counts.update(leaves)
        lower = bound if lower is None else min(lower, bound)
    return dict(report, verified_uniform_margin=str(margin), exact_subdivision_lower_bound=str(
                margin + lower / (common*margin.denominator)), leaf_counts_by_depth=dict(sorted(counts.items())),
                maximum_subdivision_depth=max(counts))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.certificate, args.workers), indent=2))
