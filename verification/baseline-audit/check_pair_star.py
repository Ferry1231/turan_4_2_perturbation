"""Evaluate each certificate family on the seven-vertex star through a fixed pair."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
from hashlib import sha256
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from compare import read_proof


@lru_cache(None)
def mask(vertices):
    return sum(1 << i for i, triple in enumerate(combinations(vertices, 3)) if sum(triple) == 2)


@lru_cache(None)
def flag(root, extension):
    return min(mask(root + tail) for tail in permutations(extension))


def evaluate(folder):
    proof = read_proof(folder)
    data = (folder / "certificate.json").read_bytes()
    if sha256(data).hexdigest() != proof["sha256"]:
        raise ValueError("Certificate changed during evaluation")
    cert = json.loads(data)
    assignments = [tuple(int(i in pair) for i in range(7)) for pair in combinations(range(7), 2)]
    ordinary = second_order = Fraction()
    for block in cert["blocks"]:
        s, size = block["s"], block["l"]
        second = block["second"]
        if second and (s, size) != (4, 5):
            raise ValueError("Unexpected perturbation family")
        p, q = cert["aux"] if second else (1, 1)
        index = {f: i for i, f in enumerate(block["flags"])}
        pairs = Counter()
        for colors in assignments:
            root = colors[:s]
            if mask(root) == block["root"]:
                i = index[flag(root, colors[s:size])]
                j = index[flag(root, colors[size:2 * size - s])]
                edge = second and sum(colors[4:]) == 2
                pairs[min(i, j), max(i, j)] += p - q * edge
        if pairs:
            sums = Counter()
            for w, v in block["terms"]:
                if type(w) is not int or w <= 0 or len(v) != len(index):
                    raise ValueError("Invalid square")
                sums[max(map(abs, v))] += w * sum(count*v[i]*v[j] for (i,j), count in pairs.items())
            value = sum(Fraction(total, 21 * q * cert["den"] * norm**2) for norm, total in sums.items())
            if second:
                second_order += value
            else:
                ordinary += value
    # All five edges contain both marked vertices. Every two edges meet in two
    # vertices, giving zero in both overlap counts entering the degree row.
    score = Fraction(5, 35) + ordinary + second_order
    upper = Fraction(proof["maximum"])
    if score > upper:
        raise ArithmeticError("Pair star exceeds the recorded exhaustive maximum")
    return dict(certificate_sha256=proof["sha256"], canonical_mask=mask(assignments[0]),
                degree_coefficient="0", ordinary_contribution=str(ordinary), score=str(score),
                **({"second_order_contribution": str(second_order)} if proof["perturbation_squares"] else {}),
                exhaustive_maximum=str(upper), maximum_minus_score=str(upper-score),
                score_attains_maximum=score == upper)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder), indent=2))
