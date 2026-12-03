"""Bound the gain from all four-root PSD matrices on an enclosed ordinary dictionary."""

import argparse
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_root_spectrum import moment_matrices, positive_leading_minors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from compare import read_proof


def five_orbits():
    triples = list(combinations(range(5), 3))
    forbid = [
        sum(1 << triples.index(t) for t in combinations(q, 3))
        for q in combinations(range(5), 4)
    ]
    maps = [
        [1 << triples.index(tuple(sorted(p[i] for i in t))) for t in triples]
        for p in permutations(range(5))
    ]
    classes = {}
    sizes = {}
    for mask in range(1024):
        if mask in classes or any(mask & f == f for f in forbid):
            continue
        images = [sum(bit for j, bit in enumerate(m) if mask >> j & 1) for m in maps]
        orbit = set(images)
        if mask != min(orbit) or any(
            images.count(h) * len(orbit) != 120 for h in orbit
        ):
            raise ArithmeticError("Invalid five-vertex relabelling orbit")
        sizes[mask] = len(orbit)
        classes.update(dict.fromkeys(orbit, mask))
    if len(classes) != 768:
        raise ArithmeticError("Incomplete five-vertex catalogue")
    return classes, sizes


def attained_deficit(path, digest, matrices, flags, denominator, classes, sizes, upper):
    data = json.loads(path.read_bytes())
    gram_den = data["denominator"]
    if (
        data["distribution_sha256"] != digest
        or type(gram_den) is not int
        or gram_den <= 0
    ):
        raise ValueError("Invalid Gram scaling or probability law")
    totals = dict.fromkeys(sizes, 0)
    numerator = 0
    for root, weight, v in data["terms"]:
        if (
            root not in matrices
            or type(weight) is not int
            or weight <= 0
            or len(v) != len(flags[root])
            or any(type(x) is not int for x in v)
        ):
            raise ValueError("Invalid four-root square")
        for flag, x in zip(flags[root], v, strict=True):
            totals[classes[flag]] += weight * x * x
        numerator += weight * sum(
            x * sum(a * y for a, y in zip(row, v, strict=True))
            for x, row in zip(v, matrices[root], strict=True)
        )
    peak = max(Fraction(totals[t], sizes[t] * gram_den) for t in sizes)
    # Take a rational interior point even when the best expectation is reached
    # only on the boundary of the verifier's strict Jensen condition.
    scale = Fraction(10**12 - 1, 10**12) / max(1, peak)
    attained = -scale * Fraction(numerator, gram_den * denominator)
    if scale * peak >= 1 or not 0 <= attained <= upper:
        raise ArithmeticError(
            "The Jensen-feasible lower example exceeds the universal bound"
        )
    return {
        "gram_sha256": sha256(path.read_bytes()).hexdigest(),
        "squares": len(data["terms"]),
        "common_scale": str(scale),
        "maximum_jensen": str(scale * peak),
        "attained_deficit": str(attained),
        "optimum_width": str(upper - attained),
    }


def check(ordinary, witness, augmented, recipe, attainment=None):
    enclosure = json.loads((witness / "enclosure.json").read_bytes())
    data = json.loads(recipe.read_bytes())
    source, comparison = read_proof(ordinary), read_proof(augmented)
    matrices, flags, denominator, digest = moment_matrices(
        witness / "distribution.json", Fraction(9, 16)
    )
    if (
        source["perturbation_squares"]
        or not comparison["perturbation_squares"]
        or enclosure["certificate_sha256"] != source["sha256"]
        or digest != data["distribution_sha256"]
        or enclosure["distribution_sha256"] != digest
        or Fraction(enclosure["degree_moment"])
        or enclosure["declared_sha256"]
        != sha256((ordinary / "declared-hosts.json").read_bytes()).hexdigest()
        or enclosure["state_sha256"]
        != json.loads((ordinary / "capture.json").read_bytes())["state_sha256"]
    ):
        raise ValueError(
            "Inconsistent ordinary enclosure, law or comparison certificate"
        )
    classes, sizes = five_orbits()
    grid = data["grid"]
    loads = {int(k): v for k, v in data["loading_numerators"].items()}
    if (
        type(grid) is not int
        or grid <= 0
        or set(loads) != set(sizes)
        or any(type(v) is not int or v < 0 for v in loads.values())
    ):
        raise ValueError(
            "The Jensen multipliers must be nonnegative on every host orbit"
        )
    checked = {}
    for root, matrix in matrices.items():
        loaded = [[v * grid for v in row] for row in matrix]
        for i, f in enumerate(flags[root]):
            loaded[i][i] += denominator * loads[classes[f]]
        count = positive_leading_minors(loaded, denominator * grid, Fraction(0))
        if count != len(matrix):
            raise ArithmeticError(
                f"Loaded four-root matrix {root} fails at minor {count + 1}"
            )
        checked[root] = count
    # For a five-host orbit T, J_T is the sum of all represented flag
    # diagonals in that orbit divided by |T|. Each J_T is at most one.
    penalty = Fraction(sum(sizes[t] * loads[t] for t in sizes), grid)
    lower = Fraction(enclosure["finite_optimum_lower"])
    if lower != Fraction(enclosure["density"]) - Fraction(enclosure["trace_slack"]):
        raise ValueError("Unexpected normalization of the ordinary weak-duality bound")
    full_lower = lower - penalty
    upper = Fraction(enclosure["finite_optimum_upper"])
    return {
        "ordinary_certificate_sha256": source["sha256"],
        "augmented_certificate_sha256": comparison["sha256"],
        "ordinary_state_sha256": enclosure["state_sha256"],
        "distribution_sha256": digest,
        "loading_sha256": sha256(recipe.read_bytes()).hexdigest(),
        "ordinary_columns": enclosure["retained_columns"],
        "trace_cap": enclosure["trace_cap"],
        "ordinary_trace_slack": enclosure["trace_slack"],
        "degree_moment": enclosure["degree_moment"],
        "five_vertex_orbit_sizes": sizes,
        "positive_leading_minors": checked,
        "ordinary_optimum_lower": str(lower),
        "ordinary_optimum_upper": str(upper),
        "maximum_four_root_expectation_deficit": str(penalty),
        **(
            {
                "attainment": attained_deficit(
                    attainment,
                    digest,
                    matrices,
                    flags,
                    denominator,
                    classes,
                    sizes,
                    penalty,
                )
            }
            if attainment
            else {}
        ),
        "augmented_same_dictionary_lower": str(full_lower),
        "same_dictionary_improvement_upper": str(upper - full_lower),
        "independent_augmented_target": comparison["target"],
        "lower_minus_independent_target": str(
            full_lower - Fraction(comparison["target"])
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ordinary", "witness", "augmented", "recipe"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--attainment",
        type=Path,
        help="Also check the four-root Gram matrices attaining the opposite bound on this law.",
    )
    a = parser.parse_args()
    print(
        json.dumps(
            check(a.ordinary, a.witness, a.augmented, a.recipe, a.attainment), indent=2
        )
    )
