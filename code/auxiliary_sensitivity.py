"""Choose an auxiliary rational for a fixed, independently generated square sum."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from search import A, AUXILIARY, Incumbent, Seven, atomic


def evaluate(cache, candidate, output):
    solution = json.loads(candidate.read_text())
    if tuple(solution["aux"]) != AUXILIARY:
        raise ValueError("Expected the primary experiment's auxiliary parameter")
    model = Seven(cache, True)
    original = Incumbent(model, candidate).scores
    at_one = Incumbent(model, candidate, auxiliary=1.0).scores
    slope = (at_one - original) / (1.0 - A)
    if np.max(slope) >= 1.0:
        raise ArithmeticError("A host slope exceeds the fixed-point threshold")

    # Each score is affine in U. The bootstrap requires every score to be
    # below U, hence U must exceed each row's fixed point. Leave a margin for
    # the rationalizer. The integer checker verifies the chosen value afresh.
    grid = 10**10
    margin = 1e-8
    left = float(np.max((original - A * slope + margin) / (1.0 - slope)))
    right = A
    if left > right:
        raise ValueError("The primary parameter misses the bootstrap margin")
    for _ in range(48):
        mid = (left + right) / 2
        row = int(np.argmax(original + (mid - A) * slope))
        if slope[row] < 0.0:
            left = mid
        else:
            right = mid
    parameter = min(Fraction(*AUXILIARY), Fraction(int(np.ceil(right * grid)), grid))
    estimated = float(np.max(original + (float(parameter) - A) * slope))
    if estimated + 1e-10 >= float(parameter):
        raise ArithmeticError("Insufficient clearance for outward rationalization")
    solution["aux"] = [parameter.numerator, parameter.denominator]
    solution["upper"] = str(estimated)
    atomic(output, solution)
    print(
        json.dumps(
            dict(
                primary=float(original.max()),
                auxiliary=str(parameter),
                candidate=estimated,
                max_slope=float(slope.max()),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.cache, args.candidate, args.output)
