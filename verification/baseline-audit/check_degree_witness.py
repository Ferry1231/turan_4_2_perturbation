"""Measure the signed degree moment in a returned primary LP witness."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_block_rescaling import degree_coefficient
from independent_verify import read_distribution


def measure(run, rounds):
    origin = json.loads((run / "origin.json").read_bytes())
    if origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0 or origin["perturb"]:
        raise ValueError("Expected an ordinary cold-start run")
    witness = run / "witnesses" / f"round-{rounds}.json"
    rows, weights, _, digest = read_distribution(witness)
    total = sum(weights)
    density = sum(h.bit_count()*w for (h, _), w in zip(rows, weights)) / 35
    moment = sum(degree_coefficient(h)*w for (h, _), w in zip(rows, weights))
    with (run / "iterations.jsonl").open() as reader:
        for line in reader:
            entry = json.loads(line, parse_float=Fraction)
            if entry["iteration"] == rounds:
                break
        else:
            raise ValueError("Missing matching round in cold solver journal")
    discrepancy = abs(abs(entry["incumbent"] - density) - entry["incumbent_gap"])
    if discrepancy > Fraction(1, 10**12) or len(rows) > entry["hosts"]:
        raise ArithmeticError("Saved host distribution does not reproduce the journal density gap")
    return dict(round=rounds, origin_sha256=sha256((run / "origin.json").read_bytes()).hexdigest(),
                witness_sha256=digest, degree_equality_enforced=origin.get("stationarity", True),
                support=len(rows), mass=str(total), minimum_mass=str(min(weights)), density=str(density),
                raw_degree_moment=str(moment), journal_density_gap_error=str(discrepancy))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("round", type=int)
    args = parser.parse_args()
    print(json.dumps(measure(args.run, args.round), indent=2))
