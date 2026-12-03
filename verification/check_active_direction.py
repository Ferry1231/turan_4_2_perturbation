"""Check one scaled inequality of a saved working LP using integer host scores."""

import argparse
import json
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from check_rayleigh import direction_scorer
from independent_verify import read_distribution, triples


def check_state(state_path, catalog, source, ray):
    raw = state_path.read_bytes()
    if sha256(raw).hexdigest() != source["state_sha256"]:
        raise ValueError("Working state and master extract have different hashes")
    state = json.loads(raw, parse_float=Fraction)
    index = source["direction_index"]
    if not 0 <= index < len(state["directions"]):
        raise ValueError("Square index outside the committed working set")
    block, vector = state["directions"][index]
    if (
        state["iteration"] != source["checkpoint"]
        or state["trace_limit"] != source["trace_limit"]
        or block != [ray[k] for k in ("s", "l", "root", "second")]
        or vector != ray["vector"]
        or state["origin"]["aux"] != ray["aux"]
    ):
        raise ValueError("Exported inequality differs from the committed column")
    ids = state["ids"]
    if not ids or ids != sorted(set(ids)) or ids[0] < 0:
        raise ValueError("Invalid committed host indices")
    wanted = set(ids)
    active, digest = [], sha256()
    count, previous = 0, -1
    with catalog.open("rb") as stream:
        for line in stream:
            mask = int(line)
            if not previous < mask < 1 << 35:
                raise ValueError("Expected strictly increasing seven-vertex masks")
            if count in wanted:
                active.append(mask)
            digest.update(mask.to_bytes(8, "little"))
            count += 1
            previous = mask
    if (
        count != 1295600
        or len(active) != len(ids)
        or active != source["active_host_masks"]
    ):
        raise ValueError("Committed host indices do not reproduce the active masks")
    return digest.hexdigest()


def check(distribution, ray, master, tolerance):
    if tolerance <= 0:
        raise ValueError("Expected positive tolerance")
    source = json.loads(master.read_bytes())
    data = json.loads(ray.read_bytes())
    value_at, denominator = direction_scorer(data)
    v = data["vector"]
    scale_squared = max(map(abs, v)) ** 2
    trace = Fraction(sum(x * x for x in v), scale_squared)
    cap = source["trace_limit"]
    if type(cap) is not int or cap <= 0:
        raise ValueError("Expected a positive integral trace cap")
    trace_row = trace / cap
    masks = source["active_host_masks"]
    edges = triples(7)
    forbidden = [
        sum(1 << edges.index(e) for e in combinations(q, 3))
        for q in combinations(range(7), 4)
    ]
    if (
        not masks
        or len(set(masks)) != len(masks)
        or any(
            type(h) is not int
            or not 0 <= h < 1 << 35
            or any(h & q == q for q in forbidden)
            for h in masks
        )
    ):
        raise ValueError("Invalid active host list")
    rows, weights, common, digest = read_distribution(distribution)
    integers = {h: value_at(h) for h in set(masks).union(h for h, _ in rows)}
    den = denominator * scale_squared
    maximum = Fraction(max(abs(integers[h]) for h in masks), den)
    norm = max(maximum, trace_row)
    mean = Fraction(
        sum(
            integers[h] * w.numerator * (common // w.denominator)
            for (h, _), w in zip(rows, weights)
        ),
        den * common,
    )
    # The primal trace slack z must itself be at most tolerance. Take its
    # most favorable admissible value to obtain a lower bound on violation.
    violation = -(mean + tolerance * trace_row) / norm
    # Every injection contributes a product of two coordinates in [-1,1],
    # optionally times A-h with 0 <= A <= 1. This remains true on every host.
    any_host_violation = max(0, -(mean + tolerance * trace_row)) / max(
        Fraction(1), trace_row
    )
    return {
        "distribution_sha256": digest,
        "direction_sha256": sha256(ray.read_bytes()).hexdigest(),
        "master_extract_sha256": sha256(master.read_bytes()).hexdigest(),
        "source_state_sha256": source["state_sha256"],
        "checkpoint": source["checkpoint"],
        "direction_index": source["direction_index"],
        "active_hosts": len(masks),
        "trace_coefficient": str(trace_row),
        "maximum_absolute_host_coefficient": str(maximum),
        "working_column_scale": str(norm),
        "unscaled_moment": str(mean),
        "scaled_violation_at_zero_trace_slack": str(-mean / norm),
        "tolerance": str(tolerance),
        "scaled_violation_lower_bound": str(violation),
        "scaled_violation_lower_bound_for_any_host_set": str(any_host_violation),
        "violates_working_tolerance": violation > tolerance,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("distribution", type=Path)
    p.add_argument("ray", type=Path)
    p.add_argument("master", type=Path)
    p.add_argument("--tolerance", type=Fraction, default=Fraction(1, 10**7))
    p.add_argument("--state", type=Path)
    p.add_argument(
        "--catalog", type=Path, help="Sorted host masks in decimal, one per line."
    )
    args = p.parse_args()
    if (args.state is None) != (args.catalog is None):
        p.error("--state and --catalog must be supplied together")
    result = check(args.distribution, args.ray, args.master, args.tolerance)
    if args.state is not None:
        result["indexed_catalog_sha256"] = check_state(
            args.state,
            args.catalog,
            json.loads(args.master.read_bytes()),
            json.loads(args.ray.read_bytes()),
        )
    print(json.dumps(result, indent=2))
    if not result["violates_working_tolerance"]:
        raise SystemExit(1)
