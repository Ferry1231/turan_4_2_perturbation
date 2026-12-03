"""Evaluate the isolated R800 perturbation square on independent thinnings of the cyclic Turan construction."""

import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "code"))
from blowups import mask
from compare import read_proof


def coprime(a, b):
    # Coefficients run from constant to leading. A constant gcd certifies
    # that the two conditional means cannot both vanish at a positive odds ratio.
    a, b = list(map(F, a)), list(map(F, b))
    while b:
        while a and len(a) >= len(b):
            factor, offset = a[-1] / b[-1], len(a) - len(b)
            for i, x in enumerate(b):
                a[i + offset] -= factor * x
            while a and not a[-1]:
                a.pop()
        a, b = b, a
    return len(a) == 1


def check(proof, direction):
    certificate = read_proof(proof)
    cert = json.loads((proof / "certificate.json").read_bytes())
    ray_bytes = direction.read_bytes()
    ray = json.loads(ray_bytes)
    (block,) = [b for b in cert["blocks"] if b["second"]]
    ((weight, stored),) = block["terms"]
    v = ray["vector"]
    if (
        ray["aux"] != cert["aux"]
        or cert["aux"] != [9, 16]
        or any(ray[k] != block[k] for k in ("s", "l", "root", "second", "flags"))
        or (ray["s"], ray["l"], ray["root"]) != (4, 5, 1)
        or [F(x, max(map(abs, stored))) for x in stored]
        != [F(x, max(map(abs, v))) for x in v]
    ):
        raise ValueError(
            "Expected the one-square certificate for the specified labelled single-edge root"
        )
    del cert["blocks"]
    lookup = dict(zip(ray["flags"], v, strict=True))
    ext = sum(1 << i for i, e in enumerate(combinations(range(5), 3)) if 4 in e)
    colors = range(3)
    roots = list(product(colors, repeat=4))
    histograms = {}
    for name, palette in (
        ("turan", colors),
        ("tripartite", colors),
        ("semibipartite", colors),
        ("unbalanced", range(2)),
    ):
        hist = Counter(mask(name, r).bit_count() for r in product(palette, repeat=4))
        if hist[1]:
            raise ArithmeticError(
                "Unexpected single-edge root in an original blow-up control"
            )
        histograms[name] = dict(sorted(hist.items()))

    @lru_cache(None)
    def coefficients(r, c):
        allowed = mask("turan", r + (c,)) & ext
        # In odds coordinates each subset of k of the n available attachment
        # edges contributes z**k/(1+z)**n to this conditional flag expectation.
        result = [0] * (allowed.bit_count() + 1)
        subset = allowed
        while True:
            result[subset.bit_count()] += lookup[1 | subset]
            if not subset:
                return tuple(result)
            subset = (subset - 1) & allowed

    profiles = {}
    for r in roots:
        if mask("turan", r) & 1:
            for c in colors:
                profiles[coefficients(r, c)] = (r, c)
    witness = next(
        (a, b)
        for a, b in combinations(profiles, 2)
        if a[-1] and b[-1] and coprime(a, b)
    )

    def evaluate(alpha, leading=False):
        root_probability = score = F()
        magnitude = max(map(abs, v))
        for r in roots:
            allowed = mask("turan", r)
            if not allowed & 1:
                continue
            edges = allowed.bit_count()
            probability = (
                F(edges == 2) if leading else alpha * (1 - alpha) ** (edges - 1)
            )
            root_probability += probability / 81
            g = []
            for c in colors:
                a = coefficients(r, c)
                g.append(
                    sum(
                        x * alpha**i * (1 - alpha) ** (len(a) - 1 - i)
                        for i, x in enumerate(a)
                    )
                    / magnitude
                )
            original = sum(
                g[i] * g[j] * (F(9, 16) - alpha * F(1 if i == j else 2, 3))
                for i, j in product(colors, repeat=2)
            )
            curvature = alpha * sum((x - y) ** 2 for x, y in combinations(g, 2)) / 9
            offset = (F(9, 16) - F(5, 9) * alpha) * sum(g) ** 2
            if original != curvature + offset or min(curvature, offset) < 0:
                raise ArithmeticError("Conditional second-variation identity failed")
            score += probability * original / (81 * 9)
        if (
            not leading
            and root_probability != alpha * (1 - alpha) * (1 + 4 * (1 - alpha)) / 9
        ):
            raise ArithmeticError("The labelled single-edge root frequency differs")
        return root_probability, score

    checks = []
    for alpha in (F(0), F(1, 2), F(9, 10), F(99, 100), F(999999, 1000000), F(1)):
        prob, q = evaluate(alpha)
        if (q > 0) != (0 < alpha < 1):
            raise ArithmeticError("Unexpected sign on the thinned construction")
        checks.append(
            dict(
                retention=str(alpha),
                density=str(F(5, 9) * alpha),
                stationarity="0",
                labelled_root_probability=str(prob),
                normalized_root_score=str(q),
                certificate_root_contribution=str(q * weight / cert["den"]),
            )
        )
    _, slope = evaluate(F(1), leading=True)
    if slope <= 0:
        raise ArithmeticError(
            "Expected a positive first-order signal at small deletion probability"
        )
    return dict(
        certificate_sha256=certificate["sha256"],
        direction_sha256=sha256(ray_bytes).hexdigest(),
        square_weight=str(F(weight, cert["den"])),
        unthinned_root_edge_counts=histograms,
        nonvanishing_profiles=[
            dict(
                root=profiles[p][0],
                extension_color=profiles[p][1],
                odds_numerator=list(p),
            )
            for p in witness
        ],
        normalized_score_per_deletion_at_zero=str(slope),
        certificate_contribution_per_deletion_at_zero=str(slope * weight / cert["den"]),
        tests=checks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof", type=Path)
    parser.add_argument("ray", type=Path)
    a = parser.parse_args()
    print(json.dumps(check(a.proof, a.ray), indent=2))
