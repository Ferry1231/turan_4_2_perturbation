"""Count legal seven-vertex hosts without a catalogue, canonicalizer or verifier."""

from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import factorial, prod
import json


def partitions(n, least=1):
    if n == 0:
        yield ()
    for size in range(least, n + 1):
        for rest in partitions(n - size, size):
            yield (size,) + rest


def minimal(masks):
    kept = []
    for mask in sorted(set(masks), key=lambda x: (x.bit_count(), x)):
        if all(mask & old != old for old in kept):
            kept.append(mask)
    return tuple(sorted(kept))


def union_bits(masks):
    mask = 0
    for m in masks:
        mask |= m
    return mask


@lru_cache(maxsize=65536)
def avoiding(clauses):
    """Count subsets of the occurring bits that contain no entire clause."""
    if not clauses:
        return 1
    if clauses[0] == 0:
        return 0
    universe = union_bits(clauses)
    bits = [1 << i for i in range(universe.bit_length()) if universe & (1 << i)]
    pivot = max(bits, key=lambda b: sum(1 << (4 - c.bit_count()) for c in clauses if c & b))
    # Excluding the orbit destroys every tetrahedron that requires the orbit.
    absent = tuple(c for c in clauses if not c & pivot)
    # Including it leaves the remaining requirements of those tetrahedra.
    present = minimal(c & ~pivot for c in clauses)
    return sum(
        avoiding(child) << (len(bits) - 1 - union_bits(child).bit_count())
        for child in (absent, present)
    )


def fixed_by(cycles):
    permutation = []
    for size in cycles:
        start = len(permutation)
        permutation.extend([*range(start + 1, start + size), start])
    orbits = {}
    count = 0
    for edge in combinations(range(7), 3):
        if edge in orbits:
            continue
        while edge not in orbits:
            orbits[edge] = 1 << count
            edge = tuple(sorted(permutation[i] for i in edge))
        count += 1
    clauses = minimal(
        union_bits(orbits[e] for e in combinations(q, 3))
        for q in combinations(range(7), 4)
    )
    return avoiding(clauses) << (count - union_bits(clauses).bit_count())


def main():
    rows = []
    for cycles in partitions(7):
        centralizer = prod(k**m * factorial(m) for k, m in Counter(cycles).items())
        rows.append(dict(cycles=cycles, permutations=factorial(7) // centralizer,
                         fixed=fixed_by(cycles)))
    order = factorial(7)
    total = sum(r["permutations"] * r["fixed"] for r in rows)
    if sum(r["permutations"] for r in rows) != order or total % order:
        raise ArithmeticError("Nonintegral Burnside average or incomplete cycle types")
    print(json.dumps(dict(labelled=rows[0]["fixed"], unlabelled=total // order,
                          fixed_point_sum=total, conjugacy_classes=rows), indent=2))


if __name__ == "__main__":
    main()
