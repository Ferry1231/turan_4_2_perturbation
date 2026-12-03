"""Find a stationary lower witness for block rescaling on a small prescribed set of hosts."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from math import gcd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from four_color_bounds import prepare_scorer, verifier
from check_block_rescaling import degree_coefficient


def maximize(rows, costs, rhs=None):
    # Nonnegative integer right-hand sides give a feasible all-slack basis.
    m, n = len(rows), len(costs)
    if rhs is None:
        rhs = [1] + [0] * (m - 1)
    if len(rhs) != m or any(type(x) is not int or x < 0 for x in rhs):
        raise ValueError("Expected one nonnegative integer right-hand side per row")
    basis = list(range(n, n+m))
    table = [row + [int(i == k) for k in range(m)] + [rhs[i]]
             for i, row in enumerate(rows)]
    table.append([-v for v in costs] + [0]*(m+1))
    divisor = 1
    while True:
        # Bland's entering and leaving variable rules include degenerate pivots.
        enter = next((j for j, value in enumerate(table[-1][:-1]) if value < 0), None)
        if enter is None:
            break
        ratios = [(Fraction(row[-1], row[enter]), basis[i], i)
                  for i, row in enumerate(table[:-1]) if row[enter] > 0]
        if not ratios:
            raise ArithmeticError("Unbounded finite host LP")
        _, _, leave = min(ratios)
        pivot_row = table[leave]
        pivot = pivot_row[enter]
        # The old basis diagonal divides every new numerator in fraction-free
        # Gauss-Jordan elimination. The new diagonal is the positive pivot.
        for i, row in enumerate(table):
            if i != leave:
                factor = row[enter]
                updated = []
                for value, other in zip(row, pivot_row):
                    quotient, remainder = divmod(pivot*value-factor*other, divisor)
                    if remainder:
                        raise ArithmeticError("Inexact tableau division")
                    updated.append(quotient)
                table[i] = updated
        divisor = pivot
        basis[leave] = enter
    weights = {b: Fraction(row[-1], divisor) for b, row in zip(basis, table)
               if b < n and row[-1]}
    if sum(weights.get(j, 0)*c for j, c in enumerate(costs)) != Fraction(table[-1][-1], divisor):
        raise ArithmeticError("The objective and basic weights disagree")
    dual = [Fraction(v, divisor) for v in table[-1][n:n+m]]
    if (any(y < 0 for y in dual)
            or any(sum(y*x for y, x in zip(dual, col)) < c for col, c in zip(zip(*rows), costs))
            or any(sum(row[j]*w for j, w in weights.items()) > b for row, b in zip(rows, rhs))
            or any(w < 0 for w in weights.values())
            or sum(y*b for y, b in zip(dual, rhs)) != Fraction(table[-1][-1], divisor)):
        raise ArithmeticError("The primal and dual witnesses do not certify the same optimum")
    return weights


def recover(certificate, host_file, workers, root_ray=None):
    cert = json.loads(certificate.read_bytes())
    if any(block["second"] for block in cert["blocks"]):
        raise ValueError("Expected only ordinary Gram blocks")
    if root_ray is not None:
        ray = json.loads(root_ray.read_bytes())
        if not ray["second"] or ray["aux"] != cert["aux"] or (ray["s"],ray["l"]) != (4,5):
            raise ValueError("The new perturbation square must have the same auxiliary")
        block = {k:ray[k] for k in ("s","l","root","flags","second")}
        cert["blocks"].append({**block, "terms":[[cert["den"],ray["vector"]]]})
    hosts = json.loads(host_file.read_bytes())
    triples = verifier.triples(7)
    forbidden = [sum(1 << triples.index(e) for e in combinations(four, 3))
                 for four in combinations(range(7), 4)]
    if hosts != sorted(set(hosts)) or not hosts or any(type(h) is not int or not 0 <= h < 1<<35
                                                       or any(h & f == f for f in forbidden) for h in hosts):
        raise ValueError("Invalid finite set of seven-vertex hosts")
    prepare_scorer(cert, workers)
    by_host = []
    for h in hosts:
        parts = [0]*len(cert["blocks"])
        verifier.score(h, parts)
        by_host.append(parts)
    degree = [int(210*degree_coefficient(h)) for h in hosts]
    rows = [[1]*len(hosts), degree, [-x for x in degree]]
    rows.extend([-v for v in block] for block in zip(*by_host))
    primitive = []
    for row in rows:
        common = gcd(*row) or 1
        primitive.append([x//common for x in row])
    weights = maximize(primitive, [h.bit_count() for h in hosts])
    if (min(weights.values()) < 0 or sum(weights.values()) != 1
            or any(sum(row[i]*w for i, w in weights.items()) > 0 for row in rows[1:])):
        raise ArithmeticError("Invalid stationary block-rescaling witness")
    return [[hosts[i], str(weights[i])] for i in sorted(weights)]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("hosts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--root-ray", type=Path, help="Also require a nonnegative moment for this four-root square.")
    args = parser.parse_args()
    args.output.write_text(json.dumps(recover(args.certificate, args.hosts, args.workers, args.root_ray), separators=(",", ":"))+"\n")
