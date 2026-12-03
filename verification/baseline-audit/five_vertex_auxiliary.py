"""Recompute the Jensen bootstrap directly from ordered roots in five-vertex hosts."""

from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import lcm
from pathlib import Path


def audit(path):
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    cert = json.loads(data)
    # Weights are divided by the squared maximum absolute vector coordinate.
    diagonal = {}
    for block in cert["blocks"]:
        if block["second"]:
            assert (block["s"], block["l"]) == (4, 5)
            for weight, vector in block["terms"]:
                den = cert["den"] * max(map(abs, vector))**2
                assert weight > 0 and den > 0 and len(vector) == len(block["flags"])
                for flag, x in zip(block["flags"], vector):
                    diagonal[flag] = diagonal.get(flag, 0) + Fraction(weight*x*x, den)
    common = lcm(*(v.denominator for v in diagonal.values()))
    integers = {flag: int(v*common) for flag, v in diagonal.items()}
    triples = list(combinations(range(5), 3))
    orders = [[triples.index(tuple(sorted(order[i] for i in triple))) for triple in triples]
              for order in permutations(range(5))]
    faces = [{triples.index(t) for t in combinations(four, 3)} for four in combinations(range(5), 4)]
    values = {}
    for mask in range(1 << len(triples)):
        edges = {i for i in range(len(triples)) if mask >> i & 1}
        if any(face <= edges for face in faces):
            continue
        score = 0
        for order in orders:
            flag = sum(1 << j for j, i in enumerate(order) if i in edges)
            score += integers.get(flag, 0)
        values[mask] = score
    best = max(values.values())
    maximum = Fraction(best, len(orders)*common)
    aux = Fraction(*cert["aux"])
    target = Fraction(*cert["target"])
    assert maximum < 1 and (not diagonal or target < aux)
    return dict(certificate_sha256=digest, legal_labelled_five_vertex_hosts=len(values),
                orders_per_host=len(orders), maximum_jensen_coefficient=str(maximum),
                maximizing_host=min(mask for mask in values if values[mask] == best),
                auxiliary=str(aux), target=str(target))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    here = Path(__file__).resolve().parent
    expected = json.loads((here/"guards.json").read_bytes())
    results = {}
    for arm in ("without-root", "with-root"):
        result = audit(here.parent/"spectral-exchange-700/epochs-7"/arm/"certificate.json")
        assert result["certificate_sha256"] == expected[arm]["sha256"]
        assert result["maximum_jensen_coefficient"] == expected[arm]["jensen_coefficient"]
        results[arm] = result
    print(json.dumps(results, indent=2))
