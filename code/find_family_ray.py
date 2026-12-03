"""Find an integer Rayleigh witness in one flag family of a rational host distribution."""

import argparse
import json
import sys
from fractions import Fraction
from math import ceil
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from check_full_spectrum import FAMILIES, family_matrices
from independent_verify import read_distribution


def weakest(distribution, root_size, flag_size, second):
    if (root_size, flag_size) not in FAMILIES or (
        second and (root_size, flag_size) != (4, 5)
    ):
        raise ValueError("Unsupported flag family")
    rows, weights, denominator, _ = read_distribution(distribution)
    masses = [
        (h, w.numerator * (denominator // w.denominator))
        for (h, _), w in zip(rows, weights, strict=True)
    ]
    best = None
    for block, matrix, divisor in family_matrices(
        root_size, flag_size, masses, denominator, second
    ):
        numeric = np.array([[x / divisor for x in row] for row in matrix])
        eigen, vectors = eigh(numeric, subset_by_index=(0, 0), driver="evr")
        if best is None or eigen[0] < best[0]:
            v = vectors[:, 0]
            vector = (
                np.rint((1 << 30) * (v / v[np.argmax(abs(v))]))
                .astype(np.int64)
                .tolist()
            )
            best = (
                eigen[0],
                {**block, "second": second, "aux": [9, 16], "vector": vector},
            )
    if best is None:
        raise ValueError("Family has no allowed root types")
    return best


def find(distribution, root_size, flag_size, second):
    return weakest(distribution, root_size, flag_size, second)[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", type=Path)
    parser.add_argument("root_size", type=int, nargs="?")
    parser.add_argument("flag_size", type=int, nargs="?")
    parser.add_argument("--second", action="store_true")
    parser.add_argument(
        "--all-ordinary",
        action="store_true",
        help="Choose the weakest direction across all ordinary families.",
    )
    parser.add_argument(
        "--shift-output",
        type=Path,
        help="Write a proposed rational shift for the independent full-spectrum check.",
    )
    args = parser.parse_args()
    if args.all_ordinary:
        if args.second or args.root_size is not None or args.flag_size is not None:
            parser.error("Choose all ordinary families or a specified family")
        families = [(s, l, False) for s, l in FAMILIES]
    else:
        if args.root_size is None or args.flag_size is None:
            parser.error("A single-family search requires both root and flag size")
        families = [(args.root_size, args.flag_size, args.second)]
    eigen, ray = min(
        (weakest(args.distribution, *family) for family in families), key=lambda t: t[0]
    )
    if args.shift_output is not None:
        # Leave room for the certified Cholesky residual when eigenvalues are small.
        shift = Fraction(max(1, ceil(max(0.0, -eigen) * 1.0001 * 10**11) + 1), 10**11)
        args.shift_output.write_text(str(shift) + "\n")
    print(json.dumps(ray, separators=(",", ":")))
