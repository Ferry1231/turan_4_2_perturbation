"""Find a rational witness for rescaling the ordinary blocks of a checked certificate."""

import argparse
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from search import Seven, weighted_gram


def stationarity(mask):
    edges = [set(t) for i, t in enumerate(combinations(range(7), 3)) if mask >> i & 1]
    meetings = [len(e & f) for e, f in combinations(edges, 2)]
    return Fraction(9 * meetings.count(0) - 2 * meetings.count(1), 210)


def rational_masses(hosts, numerical):
    masses = {int(h): Fraction(str(w)) for h, w in zip(hosts, numerical) if w > 0}
    moment = {h: stationarity(h) for h in masses}
    error = 1 - sum(masses.values())
    residual = sum(masses[h] * moment[h] for h in masses)
    first, *rest = sorted(masses, key=masses.get, reverse=True)
    second = next(h for h in rest if moment[h] != moment[first])
    correction = (-residual - moment[second] * error) / (moment[first] - moment[second])
    masses[first] += correction
    masses[second] += error - correction
    if (
        min(masses.values()) <= 0
        or sum(masses.values()) != 1
        or sum(masses[h] * moment[h] for h in masses)
    ):
        raise ArithmeticError("Rational repair did not give a stationary distribution")
    return [[h, str(w)] for h, w in sorted(masses.items())]


def discover(cache, run, certificate, iteration):
    model = Seven(cache, False)
    cert = json.loads(certificate.read_bytes())
    masks = set()
    for i in range(max(0, iteration - 50), iteration + 1):
        path = run / "witnesses" / f"round-{i}.json"
        if path.exists():
            masks.update(h for h, _ in json.loads(path.read_bytes()))
    masks = np.array(sorted(masks), dtype=np.uint64)
    indices = np.searchsorted(model.hosts, masks)
    if not np.array_equal(model.hosts[indices], masks):
        raise ValueError("Saved support contains a host outside this model")
    sample = np.random.default_rng(iteration).choice(
        len(model.hosts), 12000, replace=False
    )
    indices = np.union1d(indices, sample)
    operators = model.operators(indices)
    rows = []
    for block in cert["blocks"]:
        if block["second"]:
            continue
        key = block["s"], block["l"], block["root"], False
        spec = model.blocks[key]
        if block["flags"] != spec["flags"]:
            raise ValueError("The certificate and model flag orders differ")
        gram = weighted_gram(
            [(v, float(Fraction(w, cert["den"]))) for w, v in block["terms"]]
        )
        row = operators[key] @ (model.compress(spec, gram) * spec["norm"])
        scale = np.max(abs(row))
        if scale:
            rows.append(row / scale)
    equality = np.vstack((np.ones(len(indices)), model.station[indices]))
    solution = linprog(
        -model.edge[indices],
        A_ub=-np.array(rows),
        b_ub=np.full(len(rows), -1e-7),
        A_eq=equality,
        b_eq=[1, 0],
        bounds=(0, None),
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return rational_masses(model.hosts[indices], solution.x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "run", "certificate", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--round", type=int, default=350)
    args = parser.parse_args()
    rows = discover(args.cache, args.run, args.certificate, args.round)
    args.output.write_text(json.dumps(rows, separators=(",", ":")))
