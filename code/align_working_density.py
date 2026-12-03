"""Recover rational host masses at a solved working LP's edge density."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from independent_verify import read_distribution
from check_block_rescaling import degree_coefficient


def align_anchors(distribution, working_solution, anchors):
    rows, weights, _, _ = read_distribution(distribution)
    masses = {mask: w for (mask, _), w in zip(rows, weights)}
    if min(weights) < 0 or len(set(anchors)) != 3 or any(h not in masses for h in anchors):
        raise ValueError("Expected nonnegative masses and three distinct supported hosts")
    target = Fraction(json.loads(working_solution.read_bytes(), parse_float=Fraction)["working_objective"])
    edges = {h: h.bit_count() for h in masses}
    degree = {h: degree_coefficient(h) for h in masses}
    a, b, c = anchors
    mass_gap = 1 - sum(weights)
    edge_gap = 35 * target - sum(edges[h] * w for h, w in masses.items()) - edges[c] * mass_gap
    degree_gap = -sum(degree[h] * w for h, w in masses.items()) - degree[c] * mass_gap
    # Eliminate the change at c using total mass, then solve the two moment equations.
    ea, eb = edges[a] - edges[c], edges[b] - edges[c]
    da, db = degree[a] - degree[c], degree[b] - degree[c]
    determinant = ea * db - eb * da
    if not determinant:
        raise ValueError("The three anchor moment columns are dependent")
    change_a = (edge_gap * db - degree_gap * eb) / determinant
    change_b = (degree_gap * ea - edge_gap * da) / determinant
    masses[a] += change_a
    masses[b] += change_b
    masses[c] += mass_gap - change_a - change_b
    if min(masses.values()) < 0:
        raise ValueError("The specified anchors have insufficient mass")
    if (sum(masses.values()) != 1 or sum(edges[h] * w for h, w in masses.items()) != 35 * target
            or sum(degree[h] * w for h, w in masses.items()) != 0):
        raise ArithmeticError("The corrected masses failed their exact moment identities")
    return [[h, str(w)] for h, w in sorted(masses.items()) if w]


def align(distribution, working_solution):
    rows, weights, _, _ = read_distribution(distribution)
    if min(weights) < 0 or sum(weights) != 1:
        raise ValueError("Expected a nonnegative distribution of total mass one")
    record = json.loads(working_solution.read_bytes(), parse_float=Fraction)
    target = Fraction(record["working_objective"])
    density = sum(h.bit_count() * w for (h, _), w in zip(rows, weights)) / 35
    if not 0 <= target <= density:
        raise ValueError("The working objective must lie between zero and the input density")
    factor = target / density if density else Fraction(1)
    result = {h: w * factor for (h, _), w in zip(rows, weights)}
    result[0] = result.get(0, 0) + 1 - factor
    if sum(result.values()) != 1 or sum(h.bit_count() * w for h, w in result.items()) != 35 * target:
        raise ArithmeticError("The recovered mass or density failed its exact check")
    return [[h, str(w)] for h, w in sorted(result.items()) if w]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", type=Path)
    parser.add_argument("working_solution", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--degree-anchors", type=int, nargs=3, metavar=("A", "B", "C"),
                        help="Correct mass, density and stationarity on three supported hosts.")
    args = parser.parse_args()
    if args.degree_anchors:
        rows = align_anchors(args.distribution, args.working_solution, args.degree_anchors)
    else:
        rows = align(args.distribution, args.working_solution)
    args.output.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
