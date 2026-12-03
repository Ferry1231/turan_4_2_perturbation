"""Compute one exact moment Rayleigh quotient from a saved host distribution."""

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from independent_verify import projection, read_distribution, relabel, triples, validate


def direction_scorer(d):
    """Return an integer host scorer and its common denominator for this direction."""
    if not __debug__:
        raise RuntimeError("The flag validator requires assertions enabled")
    vector = d["vector"]
    block = {key: d[key] for key in ("s", "l", "root", "second", "flags")}
    block["terms"] = [[1, vector]]
    validate(
        {
            "den": 1,
            "stationarity": 0,
            "aux": d["aux"],
            "target": [1, 1],
            "blocks": [block],
        }
    )
    s, size, flags = d["s"], d["l"], d["flags"]
    edges = triples(7)
    lookup = {}
    for free_order in permutations(range(s, size)):
        move = relabel(size, tuple(range(s)) + free_order)
        lookup.update((move(f), v) for f, v in zip(flags, vector))
    # Enumerate ordered roots directly; only the two free sets are unordered.
    plans = []
    events = 0
    for root in permutations(range(7), s):
        rest = sorted(set(range(7)) - set(root))
        free = list(combinations(rest, size - s))
        maps = [
            projection(
                [
                    edges.index(tuple(sorted(vertices[i] for i in e)))
                    for e in triples(size)
                ]
            )
            for vertices in (root + group for group in free)
        ]
        pairs = [
            (i, j)
            for i, j in combinations(range(len(free)), 2)
            if set(free[i]).isdisjoint(free[j])
        ]
        outside = (1 << edges.index(tuple(rest))) if d["second"] else 0
        plans.append((maps, pairs, outside))
        events += len(pairs)
    a, b = d["aux"] if d["second"] else (1, 1)

    def value_at(mask):
        value = 0
        for maps, pairs, outside in plans:
            first = lookup.get(maps[0](mask))
            if first is None:
                continue
            values = [first] + [lookup[f(mask)] for f in maps[1:]]
            value += (a - b * bool(mask & outside)) * sum(
                values[i] * values[j] for i, j in pairs
            )
        return value

    return value_at, events * b


def check(distribution, ray):
    rows, weights, denominator, digest = read_distribution(distribution)
    ray_data = ray.read_bytes()
    d = json.loads(ray_data)
    value_at, event_denominator = direction_scorer(d)
    edges = triples(7)
    numerator = edge_sum = station_sum = 0
    disjoint, intersect_one = [
        [
            sum(1 << j for j in range(i) if len(set(edge) & set(edges[j])) == shared)
            for i, edge in enumerate(edges)
        ]
        for shared in (0, 1)
    ]
    for (mask, _), weight in zip(rows, weights):
        units = weight.numerator * (denominator // weight.denominator)
        edge_sum += units * mask.bit_count()
        present = [i for i in range(35) if mask >> i & 1]
        pairs0 = sum((mask & disjoint[i]).bit_count() for i in present)
        pairs1 = sum((mask & intersect_one[i]).bit_count() for i in present)
        station_sum += units * (9 * pairs0 - 2 * pairs1)
        numerator += units * value_at(mask)
    quotient = Fraction(
        numerator, denominator * event_denominator * sum(v * v for v in d["vector"])
    )
    return {
        "distribution_sha256": digest,
        "ray_sha256": hashlib.sha256(ray_data).hexdigest(),
        "block": [d["s"], d["l"], d["root"], d["second"]],
        "support": len(rows),
        "mass": str(sum(weights)),
        "minimum_mass": str(min(weights)),
        "density": str(Fraction(edge_sum, 35 * denominator)),
        "stationarity": str(Fraction(station_sum, 210 * denominator)),
        "rayleigh_quotient": str(quotient),
        "below_negative_one_in_ten_million": quotient < -Fraction(1, 10**7),
    }


def probability_displacement(distribution, reference, ray, result):
    """Bound the mass that must move to pass the tested unit Rayleigh inequality."""

    def probability(path):
        rows, weights, _, digest = read_distribution(path)
        total = sum(weights)
        if min(weights) < 0 or total <= 0:
            raise ValueError("Expected a nonnegative law with positive mass")
        return {h: w / total for (h, _), w in zip(rows, weights)}, digest

    law, digest = probability(distribution)
    other, ref_digest = probability(reference)
    if digest != result["distribution_sha256"] or Fraction(result["mass"]) != 1:
        raise ValueError("Expected the unit-mass law used in the Rayleigh check")
    tv = (
        sum(abs(law.get(h, 0) - other.get(h, 0)) for h in law.keys() | other.keys()) / 2
    )
    raw = ray.read_bytes()
    if hashlib.sha256(raw).hexdigest() != result["ray_sha256"]:
        raise ValueError("The Rayleigh direction changed during the displacement check")
    d = json.loads(raw)
    v = d["vector"]
    low, high = min(0, min(v)), max(0, max(v))
    products = (low * high, max(low**2, high**2))
    factors = (Fraction(1),)
    if d["second"]:
        auxiliary = Fraction(*d["aux"])
        factors = (auxiliary, auxiliary - 1)
    norm_squared = sum(z * z for z in v)
    atom_values = [x * y / norm_squared for x in products for y in factors]
    # A host score averages event scores in this interval, including zero for
    # a wrong root. TV times its width bounds the change in the mean score.
    width = max(atom_values) - min(atom_values)
    deficit = max(
        Fraction(0), -Fraction(1, 10**7) - Fraction(result["rayleigh_quotient"])
    )
    return {
        "reference_sha256": ref_digest,
        "tv_from_normalized_reference": str(tv),
        "host_score_lower": str(min(atom_values)),
        "host_score_upper": str(max(atom_values)),
        "minimum_tv_to_pass_single_ray": str(deficit / width),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", type=Path)
    parser.add_argument("ray", type=Path)
    parser.add_argument("--compare-law", type=Path, help="Measure total variation from this normalized source law and bound the change needed to pass the ray.")
    args = parser.parse_args()
    report = check(args.distribution, args.ray)
    if args.compare_law is not None:
        report["displacement"] = probability_displacement(args.distribution, args.compare_law, args.ray, report)
    print(json.dumps(report, indent=2))
