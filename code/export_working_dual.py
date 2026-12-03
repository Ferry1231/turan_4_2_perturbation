"""Expand a retained working-LP dual into an exact sum of weighted square vectors."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


def decimal_string(value):
    """Return the exact terminating decimal of a rational built from decimal inputs."""
    n, d = value.as_integer_ratio()
    twos = (d & -d).bit_length() - 1
    d >>= twos
    fives = 0
    while d % 5 == 0:
        d //= 5
        fives += 1
    if d != 1:
        raise ValueError("Expected a terminating decimal input")
    places = max(twos, fives)
    integer = abs(n) * 2 ** (places - twos) * 5 ** (places - fives)
    whole, tail = divmod(integer, 10**places)
    text = f"{whole}.{tail:0{places}d}" if places else str(whole)
    return "-" + text if n < 0 else text


def expand(state_dir, recipe_file):
    recipe = json.loads(recipe_file.read_bytes(), parse_float=Fraction)
    capture = json.loads((state_dir / "capture.json").read_bytes())
    raw = (state_dir / "state.json").read_bytes()
    if sha256(raw).hexdigest() != capture["state_sha256"] or recipe["state_sha256"] != capture["state_sha256"]:
        raise ValueError("The dual and the committed state disagree")
    state = json.loads(raw, parse_float=Fraction)
    origin = json.loads((state_dir / "origin.json").read_bytes())
    if (state["origin"] != origin or origin["initial_host_masks"] != [0]
            or origin["initial_directions"] != 0 or state["iteration"] != capture["round"]
            or state["incumbent_checkpoint"]["slot"] != capture["slot"]):
        raise ValueError("The saved working model does not match its cold-start capture")
    raw = (state_dir / f".incumbent-{capture['slot']}.json").read_bytes()
    if sha256(raw).hexdigest() != capture["incumbent_sha256"]:
        raise ValueError("Incumbent hash mismatch")
    previous = json.loads(raw, parse_float=Fraction)
    if previous["aux"] != origin["aux"]:
        raise ValueError("The incumbent and working state use different auxiliaries")
    weights = list(map(Fraction, recipe["weights"]))
    indices = recipe["selected_indices"]
    columns = state["directions"]
    if (
        len(weights) != len(indices) + 1
        or min(weights) < 0
        or any(type(i) is not int or not 0 <= i < len(columns) for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Invalid selection of working columns")
    sums = defaultdict(Fraction)
    for block, vector, weight in previous["terms"]:
        sums[tuple(block), tuple(vector)] += weights[0] * Fraction(weight)
    for index, weight in zip(indices, weights[1:]):
        if weight:
            block, item = columns[index]
            terms = item["terms"] if isinstance(item, dict) else [(item, 1)]
            for vector, scale in terms:
                sums[tuple(block), tuple(vector)] += weight * Fraction(scale)
    if min(sums.values(), default=0) < 0:
        raise ValueError("Negative square weight in expanded dual")
    station = weights[0] * Fraction(previous["stationarity"]) + Fraction(recipe["extra_stationarity"])
    if not origin.get("stationarity", True) and station:
        raise ValueError("Station-free working dual has a nonzero degree multiplier")
    return dict(
        iteration=state["iteration"] + 1,
        aux=previous["aux"],
        upper=decimal_string(Fraction(recipe["actual_maximum"])),
        stationarity=decimal_string(station),
        terms=[(b, v, decimal_string(w)) for (b, v), w in sums.items() if w],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_dir", type=Path)
    parser.add_argument("dual", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    solution = expand(args.state_dir, args.dual)
    args.output.write_text(json.dumps(solution, separators=(",", ":")) + "\n")
