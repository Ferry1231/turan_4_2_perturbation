"""Bound the score change on every host when rounding a working-LP dual."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from compare import read_proof


def direction_error(v, u):
    if len(v) != len(u) or not v:
        raise ValueError("Inconsistent flag coordinates")
    a, b = max(map(abs, v)), max(map(abs, u))
    if not a or not b:
        raise ValueError("Zero flag direction")
    return Fraction(max(abs(x*b-y*a) for x, y in zip(v, u)), a*b)


def check(folder, *, bind_distribution=True):
    proof = read_proof(folder)
    cert = json.loads((folder / "certificate.json").read_bytes())
    provenance = json.loads((folder / "provenance.json").read_bytes())
    data = (folder / "candidate.json").read_bytes()
    if sha256(data).hexdigest() != provenance["source_sha256"]:
        raise ValueError("Different unrounded square expansion")
    raw = json.loads(data, parse_float=Fraction)
    del data
    if raw["aux"] != cert["aux"] or raw["aux"] != [9, 16]:
        raise ValueError("Inconsistent quadratic multiplier")
    groups = defaultdict(lambda: defaultdict(Fraction))
    for key, vector, weight in raw["terms"]:
        groups[tuple(key)][tuple(vector)] += Fraction(weight)
    del raw["terms"]
    rows = {}
    for block in cert["blocks"]:
        key = tuple(block[k] for k in ("s", "l", "root", "second"))
        if key in rows or key not in groups:
            raise ValueError("Unexpected rounded block")
        rows[key] = block["terms"]
    den = cert["den"]
    # The absolute stationarity coefficient is at most 3, since it is
    # three times a difference of two probabilities.
    error = 3 * abs(Fraction(raw["stationarity"]) - Fraction(cert["stationarity"], den))
    for key, group in groups.items():
        terms = iter(rows.get(key, []))
        for vector, weight in group.items():
            if weight < 0:
                raise ValueError("Negative working square weight")
            numerator = round(den * weight)
            other = Fraction(numerator, den)
            error += abs(weight - other)
            if numerator:
                n, rounded = next(terms)
                if n != numerator:
                    raise ValueError("Unexpected rounded weight")
                # A product of two coordinates in [-1,1] changes by at
                # most twice their maximum error. Root indicators and the
                # factor A-edge have absolute value at most one.
                error += 2 * min(weight, other) * direction_error(vector, rounded)
        if next(terms, None) is not None:
            raise ValueError("Extra rounded terms")
    maximum = Fraction(proof["maximum"])
    recipe = json.loads((folder / "recipe.json").read_bytes(), parse_float=Fraction)
    if bind_distribution:
        dual = json.loads((folder / "dual.json").read_bytes(), parse_float=Fraction)
        del dual["distribution_sha256"]
        if recipe != dual:
            raise ValueError("The primal audit has a different dual recipe")
    if Fraction(raw["upper"]) != Fraction(recipe["actual_maximum"]):
        raise ValueError("The working objective and the expanded dual have different sources")
    objective = Fraction(recipe["working_objective"])
    discrepancy = abs(maximum - objective) + error
    return dict(candidate_sha256=provenance["source_sha256"], certificate_sha256=proof["sha256"],
                uniform_score_change_bound=str(error), working_objective=str(objective),
                unrounded_maximum_lower=str(maximum-error), unrounded_maximum_upper=str(maximum+error),
                maximum_to_working_objective_error_bound=str(discrepancy),
                within_tolerance=discrepancy < Fraction(1, 10**7))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = check(parser.parse_args().folder)
    print(json.dumps(result, indent=2))
    if not result["within_tolerance"]:
        raise SystemExit(1)
