"""Combine replayed ordinary-column and single-direction moment bounds at every root weight."""

import argparse
import json
import sys
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_root_jensen_budget import five_orbits


def check(folder):
    ordinary = folder / "without-root/tight-pricing"
    witness = ordinary / "finite-optimum"
    root = folder / "root-extension"
    separated = root / "single-square"
    enclosure = json.loads((witness / "enclosure.json").read_bytes())
    moment = json.loads((root / "exact-rayleigh.json").read_bytes())
    control = json.loads((separated / "optimum-comparison.json").read_bytes())
    full = json.loads((root / "capped/bound.json").read_bytes())
    ray = (root / "ray.json").read_bytes()
    direction = json.loads(ray)
    digest = sha256(ray).hexdigest()
    law = sha256((witness / "distribution.json").read_bytes()).hexdigest()
    if not (
        law == enclosure["distribution_sha256"] == moment["distribution_sha256"]
        and law == full["distribution_sha256"]
        and enclosure["state_sha256"] == full["ordinary_state_sha256"]
        and enclosure["certificate_sha256"] == full["ordinary_certificate_sha256"]
        and digest == moment["ray_sha256"] == control["ray_sha256"]
        and enclosure["certificate_sha256"] == control["original_certificate_sha256"]
        and enclosure["state_sha256"] == control["original_state_sha256"]
        and enclosure["declared_sha256"] == control["declared_sha256"]
        and direction["aux"] == [9, 16]
        and direction["second"]
        and control["added_four_root_squares"] == 1
        and F(moment["mass"]) == 1
        and F(moment["stationarity"]) == F(enclosure["degree_moment"]) == 0
        and F(enclosure["density"]) == F(moment["density"])
    ):
        raise ValueError(
            "The finite enclosure and single-root moment concern different inputs"
        )
    vector = direction["vector"]
    magnitude = max(map(abs, vector))
    trace = F(sum(x * x for x in vector), magnitude**2)
    expectation = F(moment["rayleigh_quotient"]) * trace
    classes, sizes = five_orbits()
    orbit_weights = dict.fromkeys(sizes, 0)
    for flag, value in zip(direction["flags"], vector, strict=True):
        orbit_weights[classes[flag]] += value**2
    peak = max(F(v, sizes[h] * magnitude**2) for h, v in orbit_weights.items())
    used = F(control["added_column_weight"])
    if used * peak != F(control["unrounded_maximum_jensen"]):
        raise ArithmeticError(
            "The standalone five-host and checked candidate Jensen maxima differ"
        )
    cap, slack = F(enclosure["trace_cap"]), F(enclosure["trace_slack"])
    baseline = F(enclosure["density"]) - slack
    if baseline != F(enclosure["finite_optimum_lower"]) or slack < 0:
        raise ValueError("Invalid finite ordinary lower witness")
    # Every retained ordinary column has expectation >= -slack times its
    # normalized trace. Adding w times the new square leaves cap-w*trace.
    slope = expectation + slack * trace / cap
    end = min(1 / peak, cap / trace)
    floor = baseline + min(0, end * slope)
    if slope >= 0 or not 0 < used < end or F(control["trace_cap"]) != cap:
        raise ArithmeticError("Unexpected single-direction range or slope")
    target = F(full["independent_augmented_target"])
    upper = F(enclosure["finite_optimum_upper"])
    if upper < baseline or not target < floor:
        raise ArithmeticError("The comparison does not separate the attainable targets")
    return {
        "distribution_sha256": law,
        "ray_sha256": digest,
        "independent_augmented_certificate_sha256": full[
            "augmented_certificate_sha256"
        ],
        "independent_augmented_target": str(target),
        "minimum_weight_needed_for_target": str((baseline - target) / -slope),
        "maximum_optimum_decrease": str(upper - floor),
        "minimum_gap_to_independent_augmented": str(floor - target),
        "original_certificate_sha256": enclosure["certificate_sha256"],
        "added_direction_trace": str(trace),
        "jensen_peak_per_weight": str(peak),
        "weight_upper_bound": str(end),
        "expectation_per_weight": str(expectation),
        "lower_bound_at_zero": str(baseline),
        "lower_bound_slope": str(slope),
        "lower_bound_at_used_weight": str(baseline + used * slope),
        "lower_bound_for_all_allowed_weights": str(floor),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(check(parser.parse_args().folder), indent=2))
