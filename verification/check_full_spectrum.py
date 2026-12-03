"""Prove a common lower eigenvalue bound for every seven-vertex moment block."""

import argparse
import json
import sys
from array import array
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations
from math import comb, factorial, isqrt
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from independent_verify import (
    projection,
    read_distribution,
    relabel,
    root_maps,
    triples,
)

FAMILIES = ((0, 3), (1, 3), (2, 4), (3, 4), (4, 5), (1, 4), (3, 5), (5, 6))


def flag_types(s, size):
    edges = triples(size)
    root_positions = [edges.index(e) for e in triples(s)]
    extra_positions = [i for i in range(len(edges)) if i not in root_positions]
    forbidden = [
        sum(1 << edges.index(e) for e in combinations(quad, 3))
        for quad in combinations(range(size), 4)
    ]

    def embed(mask, positions):
        return sum(((mask >> i) & 1) << pos for i, pos in enumerate(positions))

    extensions = [embed(m, extra_positions) for m in range(1 << len(extra_positions))]
    free_moves = [
        relabel(size, tuple(range(s)) + p) for p in permutations(range(s, size))
    ]
    root_moves = [relabel(s, p) for p in permutations(range(s))]
    seen = set()
    for sigma in range(1 << len(root_positions)):
        if sigma in seen:
            continue
        seen.update(move(sigma) for move in root_moves)
        root = embed(sigma, root_positions)
        flags = sorted(
            {
                min(move(root | ext) for move in free_moves)
                for ext in extensions
                if all((root | ext) & q != q for q in forbidden)
            }
        )
        if flags:
            yield {"s": s, "l": size, "root": sigma, "flags": flags}


@lru_cache(maxsize=9)
def family_plan(s, size, second):
    blocks = list(flag_types(s, size))
    lookup = array("i", [-1]) * (1 << comb(size, 3))
    actions = []
    for k, block in enumerate(blocks):
        mapping, aut = root_maps(block)
        actions.append(aut)
        for f, i in mapping.items():
            lookup[f] = k << 12 | i

    edges = triples(7)
    plans = []
    events = 0
    for root in combinations(range(7), s):
        rest = tuple(v for v in range(7) if v not in root)
        free = list(combinations(rest, size - s))
        maps = [
            projection(
                [edges.index(tuple(sorted(order[i] for i in e))) for e in triples(size)]
            )
            for order in (root + group for group in free)
        ]
        pairs = [
            (i, j)
            for i, j in combinations(range(len(free)), 2)
            if set(free[i]).isdisjoint(free[j])
        ]
        outside = (1 << edges.index(rest)) if second else 0
        plans.append((maps, pairs, outside))
        events += len(pairs)

    return blocks, actions, lookup, plans, events


def family_counts(s, size, masses, denominator, second):
    blocks, actions, lookup, plans, events = family_plan(s, size, second)
    counts = [defaultdict(int) for _ in blocks]
    for mask, mass in masses:
        for maps, pairs, outside in plans:
            flags = [lookup[move(mask)] for move in maps]
            block = flags[0] >> 12
            if block < 0 or any(f >> 12 != block for f in flags[1:]):
                raise ArithmeticError("Invalid common root")
            weight = mass * (9 - 16 * bool(mask & outside)) if second else mass
            data = counts[block]
            ids = [f & 4095 for f in flags]
            for i, j in pairs:
                a, b = ids[i], ids[j]
                data[(a, b) if a <= b else (b, a)] += weight

    divisor = 2 * events * factorial(s) * denominator * (16 if second else 1)
    return blocks, actions, counts, divisor


def root_matrix(block, actions, entries):
    dim = len(block["flags"])
    matrix = [[0] * dim for _ in range(dim)]
    for (a, b), weight in entries.items():
        for perm in actions:
            i, j = perm[a], perm[b]
            matrix[i][j] += weight
            matrix[j][i] += weight
    return matrix


def family_matrices(s, size, masses, denominator, second):
    blocks, actions, counts, divisor = family_counts(s, size, masses, denominator, second)
    for block, permutations, entries in zip(blocks, actions, counts, strict=True):
        yield block, root_matrix(block, permutations, entries), divisor


def certify_shift(matrix, denominator, shift, bits=50):
    """Certify 2^(2 bits) (M + shift I) = L L^t + R with R strictly diagonally dominant."""
    n = len(matrix)
    if denominator <= 0 or shift <= 0 or bits <= 0 or n == 0:
        raise ValueError("Expected positive scale, shift, precision and dimension")
    if any(len(row) != n for row in matrix) or any(
        matrix[i][j] != matrix[j][i] for i in range(n) for j in range(i)
    ):
        raise ValueError("Expected a symmetric square matrix")
    live = [i for i, row in enumerate(matrix) if any(row)]
    if len(live) != n:
        if not live:
            return shift
        reduced = [[matrix[i][j] for j in live] for i in live]
        margin = certify_shift(reduced, denominator, shift, bits)
        return min(shift, margin) if margin is not None else None

    # Approximate a factor at a slightly smaller shift. All subsequent tests
    # apply to the original rational shift and do not assume rounding is benign.
    scale = 1 << (2 * bits)
    divisor = denominator * shift.denominator * 100000
    multiplier = scale * shift.denominator * 100000
    delta = scale * shift.numerator * denominator * 100000
    buffer = delta // 100000
    limit = 4 << bits
    bias = n * limit**2
    width = ((2 * bias).bit_length() + 7) // 8
    base = 1 << (8 * width)
    ones = (base**n - 1) // (base - 1)
    offset = bias * ones
    rows = [[] for _ in matrix]
    columns = []
    surplus = [0] * n
    for k, row in enumerate(matrix):
        packed = offset + sum(x * col for x, col in zip(rows[k], columns) if x)
        raw = packed.to_bytes(n * width, "little")
        dots = [
            int.from_bytes(raw[j : j + width], "little") - bias
            for j in range(k * width, n * width, width)
        ]
        diagonal = row[k] * multiplier + delta - dots[0] * divisor
        pivot_squared = (diagonal - buffer) // divisor
        if pivot_squared <= 0:
            return None
        pivot = isqrt(pivot_squared)
        if pivot > limit:
            return None
        surplus[k] += diagonal - pivot**2 * divisor
        column = [0] * k + [pivot]
        pivot_units = pivot * divisor
        for i in range(k + 1, n):
            entry = row[i] * multiplier - dots[i - k] * divisor
            value = (2 * entry + pivot_units) // (2 * pivot_units)
            if abs(value) > limit:
                return None
            rows[i].append(value)
            column.append(value)
            error = abs(entry - value * pivot_units)
            surplus[i] -= error
            surplus[k] -= error
        digits = b"".join((v + limit).to_bytes(width, "little") for v in column)
        columns.append(int.from_bytes(digits, "little") - limit * ones)
    minimum = min(surplus)
    return Fraction(minimum, scale * divisor) if minimum > 0 else None


def check_family(job):
    s, size, second, masses, denominator, shift = job
    checks = []
    for block, matrix, divisor in family_matrices(s, size, masses, denominator, second):
        margin = certify_shift(matrix, divisor, shift)
        checks.append(
            {
                "root_size": s,
                "flag_size": size,
                "root_mask": block["root"],
                "perturbation": second,
                "dimension": len(matrix),
                "positive_residual_margin": str(margin) if margin is not None else None,
            }
        )
    return checks


def check(distribution, shift, with_root, workers):
    if workers < 1 or shift <= 0:
        raise ValueError("Expected positive shift and worker count")
    rows, weights, denominator, digest = read_distribution(distribution)
    masses = [
        (row[0], w.numerator * (denominator // w.denominator))
        for row, w in zip(rows, weights)
    ]
    families = [(s, size, False) for s, size in FAMILIES]
    if with_root:
        families.append((4, 5, True))
    jobs = [
        (s, size, second, masses, denominator, shift) for s, size, second in families
    ]
    with Pool(min(workers, len(jobs))) as pool:
        blocks = [b for family in pool.map(check_family, jobs) for b in family]
    if len(blocks) != (39 if with_root else 35):
        raise ArithmeticError("Unexpected number of moment blocks")
    return {
        "distribution_sha256": digest,
        "strict_lower_bound": str(-shift),
        "precision_bits": 50,
        "blocks": blocks,
        "all_above_bound": all(
            b["positive_residual_margin"] is not None for b in blocks
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", type=Path)
    parser.add_argument("--shift", type=Fraction, default=Fraction(1, 10**7))
    parser.add_argument("--without-perturbation", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = check(
        args.distribution, args.shift, not args.without_perturbation, args.workers
    )
    print(json.dumps(result, indent=2))
    if not result["all_above_bound"]:
        raise SystemExit(1)
