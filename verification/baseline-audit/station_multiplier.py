"""Bound the ordinary multiplier using the eight seven-vertex ABB host profiles."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import comb
from pathlib import Path


@lru_cache(None)
def mask(classes):
    return sum(1 << j for j, triple in enumerate(combinations(classes, 3)) if sum(triple) == 1)


@lru_cache(None)
def flag(root, extension):
    return min(mask(root + tail) for tail in permutations(extension))


def compute(certificate, blowups, deletion):
    data = certificate.read_bytes()
    digest = sha256(data).hexdigest()
    cert = json.loads(data)
    assert all(b["second"] is False for b in cert["blocks"])
    degree = Fraction(cert["stationarity"], cert["den"])
    target = Fraction(*cert["target"])
    profiles = []
    for k in range(8):
        assignments = [tuple(int(i in a) for i in range(7)) for a in combinations(range(7), k)]
        edges = [set(e) for e in combinations(range(7), 3) if sum(assignments[0][i] for i in e) == 1]
        overlaps = Counter(len(a & b) for a, b in combinations(edges, 2))
        row = 3 * (Fraction(overlaps[0], 70) - Fraction(overlaps[1], 315))
        pure = Fraction(len(edges), 35)
        for b in cert["blocks"]:
            s, size = b["s"], b["l"]
            index = {f: i for i, f in enumerate(b["flags"])}
            pairs = Counter()
            for c in assignments:
                root = c[:s]
                if mask(root) == b["root"]:
                    i = index[flag(root, c[s:size])]
                    j = index[flag(root, c[size:2 * size - s])]
                    pairs[min(i, j), max(i, j)] += 1
            if pairs:
                numerators = Counter()
                for w, v in b["terms"]:
                    assert type(w) is int and w > 0
                    m = max(map(abs, v))
                    numerators[m] += w * sum(count * v[i] * v[j] for (i, j), count in pairs.items())
                pure += sum(Fraction(n, m*m*cert["den"]*len(assignments)) for m, n in numerators.items())
        score = pure + degree * row
        assert score <= target
        profiles.append((k, mask(assignments[0]), row, pure, score))
    direct = json.loads(blowups.read_bytes())
    control = json.loads(deletion.read_bytes())
    assert digest == direct["certificate_sha256"] == control["certificate_sha256"]
    assert profiles[1][1] == control["zero_station_maximizer"]
    assert profiles[1][3] == Fraction(control["zero_station_maximum"])
    for p, name in [(Fraction(1, 3), "semibipartite"), (Fraction(1, 2), "unbalanced")]:
        weights = [comb(7, k)*p**k*(1-p)**(7-k) for k in range(8)]
        for column, key in [(2, "stationarity"), (4, "score")]:
            value = sum(w * h[column] for w, h in zip(weights, profiles))
            assert value == Fraction(direct["tests"][name][key])
    lower, lower_k = max(((target-pure)/row, k) for k, _, row, pure, _ in profiles if row < 0)
    upper, upper_k = min(((target-pure)/row, k) for k, _, row, pure, _ in profiles if row > 0)
    assert 0 < lower <= degree <= upper
    return dict(certificate_sha256=digest, target=str(target), multiplier=str(degree),
                profiles=[dict(a_vertices=k, host=h, stationarity=str(row), pure_score=str(pure),
                               original_score=str(score)) for k, h, row, pure, score in profiles],
                necessary_lower=str(lower), lower_a_vertices=lower_k, necessary_upper=str(upper),
                upper_a_vertices=upper_k, width=str(upper-lower))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = ArgumentParser(description=__doc__)
    for name in ("certificate", "blowups", "deletion"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compute(args.certificate, args.blowups, args.deletion), indent=2))
