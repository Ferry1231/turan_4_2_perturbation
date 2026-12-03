"""Turn decimal search output into an integer sum of rank-one squares."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


def invalid_number(value):
    raise ValueError(f"Expected an integer or a quoted decimal, received {value}")


def write_candidate(solution, output):
    fields = ("s", "l", "root", "second")
    blocks = {}
    # Fill the remaining legal families independently of any solver state.
    from itertools import combinations, permutations

    def flags(k):
        if k in blocks:
            return blocks[k]
        s, l, root, _second = k
        triples = list(combinations(range(l), 3))
        rootbits = [triples.index(t) for t in combinations(range(s), 3)]
        freebits = sorted(set(range(len(triples))) - set(rootbits))
        fixed = sum(((root >> j) & 1) << p for j, p in enumerate(rootbits))
        bad = [
            sum(1 << triples.index(t) for t in combinations(q, 3))
            for q in combinations(range(l), 4)
        ]
        perms = [tuple(range(s)) + p for p in permutations(range(s, l))]
        maps = [
            [triples.index(tuple(sorted(p[i] for i in t))) for t in triples]
            for p in perms
        ]
        result = set()
        for raw in range(1 << len(freebits)):
            h = fixed | sum(((raw >> j) & 1) << p for j, p in enumerate(freebits))
            if all(h & m != m for m in bad):
                result.add(
                    min(
                        sum(((h >> p) & 1) << j for j, p in enumerate(move))
                        for move in maps
                    )
                )
        blocks[k] = sorted(result)
        return blocks[k]

    den = 1 << 52
    sums = defaultdict(lambda: defaultdict(Fraction))
    for k, v, w in solution["terms"]:
        sums[tuple(k)][tuple(v)] += Fraction(w)
    selected = []
    for k, terms in sorted(sums.items()):
        rows = []
        for v, w in terms.items():
            numerator = round(w * den)
            if numerator < 0:
                raise ValueError("Negative square multiplier")
            if numerator:
                magnitude = max(map(abs, v))
                grid = 1 << 50
                # An exact rescaling cancels when the checker divides by the
                # infinity norm. Only round when the grid misses a coordinate.
                if grid % magnitude == 0:
                    vector = v
                else:
                    vector = [round(Fraction(x * grid, magnitude)) for x in v]
                divisor = math.gcd(*vector)
                if divisor > 1:
                    vector = [x // divisor for x in vector]
                rows.append([numerator, vector])
        if rows:
            selected.append(dict(zip(fields, k), flags=flags(k), terms=rows))
    # The rounding margin only proposes a target. Acceptance requires a fresh
    # integer evaluation of every row, including the proposed target comparison.
    grid = 10**11
    target = Fraction(math.ceil(Fraction(solution["upper"]) * grid) + 1, grid)
    cert = {
        "den": den,
        "aux": solution["aux"],
        "target": [target.numerator, target.denominator],
        "stationarity": round(den * Fraction(solution["stationarity"])),
        "blocks": selected,
    }
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(cert, separators=(",", ":")))
    tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("solution", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--provenance", type=Path)
    args = p.parse_args()
    data = args.solution.read_bytes()
    solution = json.loads(data, parse_float=invalid_number, parse_constant=invalid_number)
    write_candidate(solution, args.output)
    if args.provenance is not None:
        record = {
            "source_file": args.solution.name,
            "source_sha256": hashlib.sha256(data).hexdigest(),
            "solution_iteration": solution["iteration"],
            "certificate_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        }
        args.provenance.write_text(json.dumps(record, indent=2) + "\n")
