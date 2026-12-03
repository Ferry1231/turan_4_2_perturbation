"""Measure the Jensen-limited deficit of each retained root direction on a common witness."""

import argparse
import json
import sys
from fractions import Fraction as F
from hashlib import sha256
from math import lcm
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "baseline-audit"))
from check_root_jensen_budget import five_orbits
from check_root_spectrum import moment_matrices
from stationary_block_witness import maximize


def check(folder):
    witness = folder / "without-root/tight-pricing/finite-optimum"
    root = folder / "root-extension/capped"
    enclosure = json.loads((witness / "enclosure.json").read_bytes())
    bracket = json.loads((root / "bracket.json").read_bytes())
    raw = (root / "grams.json").read_bytes()
    data = json.loads(raw)
    matrices, flags, denominator, law = moment_matrices(
        witness / "distribution.json", F(9, 16)
    )
    if not (
        law
        == enclosure["distribution_sha256"]
        == data["distribution_sha256"]
        == bracket["distribution_sha256"]
        and sha256(raw).hexdigest() == bracket["attainment"]["gram_sha256"]
        and enclosure["state_sha256"] == bracket["ordinary_state_sha256"]
        and F(enclosure["degree_moment"]) == 0
    ):
        raise ValueError(
            "Inconsistent ordinary enclosure, root Gram study and host law"
        )
    classes, sizes = five_orbits()
    types = sorted(sizes)
    cap, slack = F(enclosure["trace_cap"]), F(enclosure["trace_slack"])

    def deficit_of(vector, matrix, divisor):
        value = sum(
            x * sum(y * a for y, a in zip(vector, row, strict=True))
            for x, row in zip(vector, matrix, strict=True)
        )
        return -F(value, divisor * max(map(abs, vector)) ** 2)

    loads, traces, deficits = [], [], []
    for sigma, _, v in data["terms"]:
        q = max(map(abs, v)) ** 2
        by_type = dict.fromkeys(types, 0)
        for flag, x in zip(flags[sigma], v, strict=True):
            by_type[classes[flag]] += x * x
        loads.append([F(by_type[h], q * sizes[h]) for h in types])
        traces.append(F(sum(x * x for x in v), q))
        deficits.append(deficit_of(v, matrices[sigma], denominator))
    all_indices = list(range(len(loads)))
    constraints = [*zip(*loads), [t / cap for t in traces]]
    discounted = [d - slack * t / cap for d, t in zip(deficits, traces, strict=True)]
    base = F(enclosure["finite_optimum_lower"])

    def optimum(rows, bounds, objective):
        scales = [
            lcm(b.denominator, *(x.denominator for x in row))
            for row, b in zip(rows, bounds, strict=True)
        ]
        design = [
            [int(x * s) for x in row] for row, s in zip(rows, scales, strict=True)
        ]
        rhs = [int(s * b) for s, b in zip(scales, bounds, strict=True)]
        cscale = lcm(*(x.denominator for x in objective))
        weights = maximize(design, [int(x * cscale) for x in objective], rhs)
        return sum((w * objective[i] for i, w in weights.items()), F()), weights

    def solve(indices, costs):
        rows = [[row[i] for i in indices] for row in constraints]
        value, weights = optimum(rows, [1] * len(rows), [costs[i] for i in indices])
        return value, {str(indices[i]): str(w) for i, w in sorted(weights.items())}

    deficit, weights = solve(all_indices, deficits)
    gain, adjusted = solve(all_indices, discounted)
    if (
        not F(bracket["attainment"]["attained_deficit"])
        <= deficit
        <= F(bracket["maximum_four_root_expectation_deficit"])
    ):
        raise ArithmeticError(
            "The finite root-dictionary optimum lies outside the full-cone enclosure"
        )
    singles = [solve([i], discounted)[0] for i in all_indices]
    omissions = [
        solve([j for j in all_indices if j != i], discounted)[0] for i in all_indices
    ]
    if min(gain - v for v in singles + omissions) < 0:
        raise ArithmeticError("A restricted direction set improved the full optimum")
    # The two ordinary witnesses must be tested against the SAME vector of
    # root weights. The epigraph variable measures improvement below baseline.
    other = witness / "uncapped"
    second = json.loads((other / "enclosure.json").read_bytes())
    matrices2, flags2, divisor2, law2 = moment_matrices(
        other / "distribution.json", F(9, 16)
    )
    if (
        law2 != second["distribution_sha256"]
        or second["state_sha256"] != enclosure["state_sha256"]
        or F(second["trace_slack"])
        or F(second["degree_moment"])
        or flags2 != flags
    ):
        raise ValueError(
            "The second law must cover the same ordinary columns with zero trace slack"
        )
    costs2 = [
        deficit_of(v, matrices2[sigma], divisor2) for sigma, _, v in data["terms"]
    ]
    base2 = F(second["density"])
    individual2, _ = optimum(list(zip(*loads)), [1] * len(types), costs2)
    top = max(base, base2)
    rows = [list(row) + [0] for row in constraints]
    rows.extend([[-x for x in c] + [1] for c in (discounted, costs2)])
    improvement, _ = optimum(
        rows, [1] * len(constraints) + [top - base, top - base2], [0] * len(loads) + [1]
    )
    common_floor = top - improvement
    if common_floor < max(base - gain, base2 - individual2):
        raise ArithmeticError(
            "The common witness envelope is weaker than an individual witness"
        )
    return {
        "distribution_sha256": law,
        "grams_sha256": sha256(raw).hexdigest(),
        "second_distribution_sha256": law2,
        "unlimited_ordinary_trace_lower_bound": str(base2 - individual2),
        "common_witness_lower_bound": str(common_floor),
        "common_gap_to_independent_augmented": str(
            common_floor - F(bracket["independent_augmented_target"])
        ),
        "root_masks": [row[0] for row in data["terms"]],
        "jensen_supremum": str(deficit),
        "maximizing_boundary_weights": weights,
        "trace_adjusted_supremum": str(gain),
        "trace_adjusted_weights": adjusted,
        "full_dictionary_lower_bound": str(base - gain),
        "gap_to_independent_augmented": str(
            base - gain - F(bracket["independent_augmented_target"])
        ),
        "single_direction_suprema": list(map(str, singles)),
        "loss_of_supremum_on_deletion": [str(gain - x) for x in omissions],
    }


def fitted(folder, proof):
    """Evaluate the unrounded weights already validated by the separated-optimum comparison."""
    root = folder / "root-extension/capped"
    study = json.loads((root / "direction-budget.json").read_bytes())
    comparison = json.loads((proof / "optimum-comparison.json").read_bytes())
    enclosure = json.loads(
        (
            folder / "without-root/tight-pricing/finite-optimum/enclosure.json"
        ).read_bytes()
    )
    raw = (root / "grams.json").read_bytes()
    terms = json.loads(raw)["terms"]
    weights = list(map(F, comparison["added_column_weights"]))
    if not (
        study["grams_sha256"] == comparison["gram_sha256"] == sha256(raw).hexdigest()
        and comparison["original_state_sha256"] == enclosure["state_sha256"]
        and study["distribution_sha256"] == enclosure["distribution_sha256"]
        and F(comparison["trace_cap"]) == F(enclosure["trace_cap"])
    ):
        raise ValueError(
            "The refitted coefficients and direction study belong to different models"
        )
    from independent_verify import projection, triples

    classes, sizes = five_orbits()
    project = projection([triples(5).index(e) for e in triples(4)])
    total = dict.fromkeys(sizes, F())
    used = F()
    for (sigma, _, vector), w, solo in zip(
        terms, weights, study["single_direction_suprema"], strict=True
    ):
        norm = max(map(abs, vector)) ** 2
        flags = sorted(h for h in classes if project(h) == sigma)
        loads = dict.fromkeys(sizes, F())
        for h, x in zip(flags, vector, strict=True):
            t = classes[h]
            loads[t] += F(x * x, sizes[t] * norm)
        # On a single positive-gain column, the optimum is the slope
        # divided by the largest coefficient of the Jensen and trace rows.
        peak = max(
            max(loads.values()),
            F(sum(x * x for x in vector), norm) / F(enclosure["trace_cap"]),
        )
        if F(solo) <= 0 or w < 0:
            raise ArithmeticError(
                "Expected a positive-gain single-column test and a nonnegative fitted weight"
            )
        used += w * F(solo) * peak
        for t, a in loads.items():
            total[t] += w * a
    ratio = used / F(study["trace_adjusted_supremum"])
    if not 0 <= ratio <= 1 or max(total.values()) != F(
        comparison["unrounded_maximum_jensen"]
    ):
        raise ArithmeticError(
            "The reconstructed moment budget or maximum Jensen coefficient is inconsistent"
        )
    return {
        "certificate_sha256": comparison["new_certificate_sha256"],
        "grams_sha256": study["grams_sha256"],
        "distribution_sha256": study["distribution_sha256"],
        "unrounded_maximum_jensen": str(max(total.values())),
        "used_trace_adjusted_deficit": str(used),
        "fraction_of_law_supremum": str(ratio),
        "lower_bound_at_fitted_weights": str(
            F(enclosure["finite_optimum_lower"]) - used
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--fitted",
        type=Path,
        help="Evaluate independently verified weights from this matching separated proof.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            fitted(args.folder, args.fitted) if args.fitted else check(args.folder),
            indent=2,
        )
    )
