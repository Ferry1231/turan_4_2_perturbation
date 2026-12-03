"""Fit five-host multipliers to cover the negative four-root spectrum of a verified law."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from check_full_spectrum import family_matrices
from check_root_jensen_budget import five_orbits
from independent_verify import read_distribution


def fit(distribution, attainment=None):
    rows, weights, denominator, digest = read_distribution(distribution)
    units = [(h, int(w * denominator)) for (h, _), w in zip(rows, weights, strict=True)]
    classes, sizes = five_orbits()
    types = sorted(sizes)
    objective = np.array([sizes[t] for t in types])
    # One unit in the LP is one billionth of the unscaled quadratic form.
    unit = 1e-9
    matrices = []
    for spec, matrix, divisor in family_matrices(4, 5, units, denominator, True):
        labels = np.array([types.index(classes[f]) for f in spec["flags"]])
        matrix = np.array([[v / divisor for v in row] for row in matrix]) / unit
        matrices.append((spec["root"], labels, matrix))
    a, b = [], []
    directions = []
    weights = []
    load = np.zeros(len(types))
    best = None
    for iteration in range(80):
        worst = 0.0
        for root, labels, matrix in matrices:
            eigen, vectors = np.linalg.eigh(matrix + np.diag(load[labels]))
            worst = max(worst, -eigen[0])
            for j in np.flatnonzero(eigen < -1e-5)[:8]:
                v = vectors[:, j]
                a.append(-np.bincount(labels, weights=v * v, minlength=len(types)))
                b.append(float(v @ matrix @ v))
                if attainment:
                    directions.append((root, v))
        candidate = load + worst + 1e-4
        if best is None or candidate @ objective < best @ objective:
            best = candidate
        if worst < 1e-4 or best @ objective - load @ objective < 0.08:
            break
        result = linprog(objective, A_ub=a, b_ub=b, bounds=(0, None), method="highs-ds")
        if not result.success:
            raise ArithmeticError(result.message)
        load = result.x
        if attainment:
            weights = -result.ineqlin.marginals
    if attainment:
        vector_scale, weight_scale = 2**30, 10**12
        terms = [
            (
                root,
                int(np.floor(w * weight_scale)),
                np.rint(v * vector_scale).astype(np.int64).tolist(),
            )
            for w, (root, v) in zip(weights, directions[: len(weights)], strict=True)
            if w * weight_scale >= 1
        ]
        attainment.write_text(
            json.dumps(
                {
                    "distribution_sha256": digest,
                    "denominator": weight_scale * vector_scale**2,
                    "terms": terms,
                },
                separators=(",", ":"),
            )
            + "\n"
        )
    grid = 10**15
    nums = np.ceil(best * unit * grid).astype(np.int64)
    return {
        "distribution_sha256": digest,
        "grid": grid,
        "loading_numerators": dict(zip(types, map(int, nums), strict=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", type=Path)
    parser.add_argument(
        "--attainment",
        type=Path,
        help="Write an integer Gram decomposition from the last restricted LP dual.",
    )
    a = parser.parse_args()
    print(json.dumps(fit(a.distribution, a.attainment), indent=2))
