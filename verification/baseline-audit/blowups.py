"""Compare exact color sampling to the integer host verifier, block by block."""

import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from math import prod
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import independent_verify as verifier


def edge(name, a, b, c):
    colors = (a, b, c)
    if name == "turan":
        return len(set(colors)) == 3 or any(
            colors.count(i) == 2 and (i + 1) % 3 in colors for i in colors
        )
    if name == "tripartite":
        return len(set(colors)) == 3
    return colors.count(0) == 1


@lru_cache(None)
def mask(name, colors):
    return sum(1 << i for i, e in enumerate(combinations(colors, 3)) if edge(name, *e))


def minors(matrix):
    # All principal minors characterize PSD of a real symmetric matrix.
    def det(a):
        if not a:
            return 1
        return sum(
            (-1) ** j * x * det([r[:j] + r[j + 1 :] for r in a[1:]])
            for j, x in enumerate(a[0])
        )

    return [
        det([[matrix[i][j] for j in group] for i in group])
        for k in range(1, len(matrix) + 1)
        for group in combinations(range(len(matrix)), k)
    ]


def colors_report(name, colors):
    q = len(colors)
    rows = Counter(mask(name, tuple(sorted(c))) for c in product(colors, repeat=7))
    assert all(
        not all(edge(name, *e) for e in combinations(c, 3))
        for c in product(colors, repeat=4)
    )
    deg = [
        F(sum(edge(name, i, j, k) for j, k in product(colors, repeat=2)), q * q)
        for i in colors
    ]
    density = sum(deg) / q
    station = 3 * (density * density - sum(x * x for x in deg) / q)
    kernel = [
        [F(9, 16) - F(sum(edge(name, i, j, z) for z in colors), q) for j in colors]
        for i in colors
    ]
    return rows, density, station, kernel


def block_value(b, name, colors, kernel, den, masses=None):
    s, l, root = b["s"], b["l"], b["root"]
    index = {v: i for i, v in enumerate(b["flags"])}
    if masses is None:
        masses = [1] * len(colors)
    if len(set(colors)) != len(colors) or len(masses) != len(colors) or any(type(m) is not int or m <= 0 for m in masses):
        raise ValueError("Expected distinct colors with positive integer sampling masses")
    color_mass = dict(zip(colors, masses))
    q = sum(masses)
    private = list(product(colors, repeat=l-s))
    extension_mass = [prod(color_mass[x] for x in u) for u in private]

    @lru_cache(None)
    def profile(r):
        coords = []
        for u in private:
            flag = min(mask(name, r + v) for v in permutations(u))
            coords.append(index[flag])
        return tuple(coords)

    profiles = Counter()
    for r in product(colors, repeat=s):
        if mask(name, r) == root:
            profiles[profile(r)] += prod(color_mass[x] for x in r)
    # Store sparse integer coefficients for the quadratic polynomial in v.
    form = Counter()
    for ids, count in profiles.items():
        for i, a in enumerate(ids):
            for j, c in enumerate(ids):
                coeff = kernel[i][j] * 16 * q if b["second"] else 1
                assert int(coeff) == coeff
                form[min(a, c), max(a, c)] += count * extension_mass[i] * extension_mass[j] * int(coeff)
    entries = [(i, j, v) for (i, j), v in form.items() if v]
    numer = Counter()
    for w, vec in b["terms"]:
        assert type(w) is int and w > 0 and len(vec) == len(index) and any(vec)
        value = sum(c * vec[i] * vec[j] for i, j, c in entries)
        numer[max(map(abs, vec)) ** 2] += w * value
    scale = den * q ** (2 * l - s) * (16 * q if b["second"] else 1)
    return sum((F(n, m * scale) for m, n in numer.items()), F())


def run(path, workers):
    buf = path.read_bytes()
    digest = sha256(buf).hexdigest()
    cert = json.loads(buf)
    del buf
    verifier.validate(cert)
    verifier.DEN = cert["den"]
    verifier.STATION = cert["stationarity"]
    verifier.FIXED_ABLATION = True
    triples = list(combinations(range(7), 3))
    verifier.T7 = triples
    verifier.DIS, verifier.ONE = (
        [
            sum(1 << j for j in range(i) if len(set(t) & set(triples[j])) == k)
            for i, t in enumerate(triples)
        ]
        for k in (0, 1)
    )
    verifier.COMMON, verifier.PLANS, verifier.TABLES = verifier.build(cert, workers)
    target = F(*cert["target"])
    gamma = F(verifier.STATION, verifier.DEN)
    blocks = [b for group in verifier.group_blocks(cert).values() for b in group]
    output = {}
    for name, colors, required in [
        ("turan", (0, 1, 2), F(5, 9)),
        ("tripartite", (0, 1, 2), F(2, 9)),
        ("semibipartite", (0, 1, 2), F(4, 9)),
        ("unbalanced", (0, 1), F(3, 8)),
    ]:
        rows, d, t, k = colors_report(name, colors)
        assert d == required and (t == 0 if name != "unbalanced" else t < 0)
        psd = minors(k)
        assert min(psd) >= 0
        weights = [[h, str(F(c, len(colors) ** 7))] for h, c in sorted(rows.items())]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "weights.json"
            p.write_text(json.dumps(weights))
            pair = verifier.distribution_pairing(p, target, cert)
        assert (
            F(pair["total_mass"]) == 1
            and F(pair["density"]) == d
            and F(pair["stationarity_contribution"]) == gamma * t
        )
        recomputed = [block_value(b, name, colors, k, cert["den"]) for b in blocks]
        assert len(recomputed) == len(pair["block_pairings"])
        for b, value, v in zip(blocks, recomputed, pair["block_pairings"]):
            assert all(b[x] == v[x] for x in ("s", "l", "root", "second"))
            assert value == F(v["value"]) and value >= 0, (
                name,
                b["s"],
                b["l"],
                b["root"],
                value,
                v,
            )
        score = d + gamma * t + sum(recomputed)
        assert score == target - F(pair["average_host_slack"]) and score <= target
        if t == 0:
            assert score >= d
        output[name] = dict(
            colors=list(colors),
            density=str(d),
            stationarity=str(t),
            score=str(score),
            ordinary=pair["ordinary_square_contribution"],
            perturbation=pair["perturbation_square_contribution"],
            minimum_kernel_principal_minor=str(min(psd)),
            conditional_kernel=[[str(v) for v in row] for row in k],
            blocks=pair["block_pairings"],
            color_samples=len(colors) ** 7,
            host_masks=len(rows),
        )
    return dict(
        certificate_sha256=digest, gamma=str(gamma), target=str(target), tests=output
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the audit with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("certificate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.certificate, a.workers), indent=2) + "\n")
