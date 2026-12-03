"""Recover both sides of a block-rescaling optimum from its active host and block indices."""

import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from check_block_rescaling import block_values, degree_coefficient
from independent_verify import validate
from verify_block_optimum import expand


def solve(matrix, rhs):
    size = len(rhs)
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError("Expected a square basis matrix")
    rows = []
    for row, target in zip(matrix, rhs):
        line = [*row, target]
        denominator = math.lcm(*(v.denominator for v in line))
        rows.append([int(v * denominator) for v in line])
    previous = 1
    for k in range(size - 1):
        pivot_row = next((i for i in range(k, size) if rows[i][k]), None)
        if pivot_row is None:
            raise ArithmeticError("Singular basis")
        rows[k], rows[pivot_row] = rows[pivot_row], rows[k]
        pivot = rows[k][k]
        for i in range(k + 1, size):
            for j in range(k + 1, size + 1):
                value = rows[i][j] * pivot - rows[i][k] * rows[k][j]
                rows[i][j], remainder = divmod(value, previous)
                if remainder:
                    raise ArithmeticError("Inexact Bareiss division")
        previous = pivot
    solution = [0] * size
    for i in reversed(range(size)):
        tail = sum(rows[i][j] * solution[j] for j in range(i + 1, size))
        solution[i] = Fraction(rows[i][-1] - tail, rows[i][i])
    return solution


def recover(source, basis_path, out):
    raw = source.read_bytes()
    basis = json.loads(basis_path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != basis["source_sha256"]:
        raise ValueError("The basis belongs to a different source certificate")
    cert = json.loads(raw)
    validate(cert)
    hosts = basis["hosts"]
    model = basis["include_perturbation"]
    zero = set(basis["zero_scales"])
    included = [i for i, b in enumerate(cert["blocks"]) if model or not b["second"]]
    if len(set(hosts)) != len(hosts) or not zero.issubset(included):
        raise ValueError("Invalid basis indices")
    indices = [i for i in included if i not in zero]
    free_stationarity = basis.get("free_stationarity", True)
    if type(free_stationarity) is not bool:
        raise ValueError("Expected a Boolean choice of degree stationarity")
    if len(hosts) != 1 + int(free_stationarity) + len(indices):
        raise ValueError("Expected one active host for each independent coefficient")
    equations = [[1] * len(hosts)]
    if free_stationarity:
        equations.append([degree_coefficient(h) for h in hosts])
    for i in indices:
        denominator, values = block_values(cert, cert["blocks"][i], hosts)
        equations.append([Fraction(v, denominator) for v in values])
    masses = solve(equations, [1] + [0] * (len(equations) - 1))
    costs = [Fraction(h.bit_count(), 35) for h in hosts]
    target, *coefficients = solve(list(zip(*equations)), costs)
    negative_gamma = coefficients.pop(0) if free_stationarity else 0
    negative_scales = coefficients
    if (
        min(masses) < 0
        or max(negative_scales) > 0
        or sum(w * c for w, c in zip(masses, costs)) != target
    ):
        raise ArithmeticError(
            "The supplied basis does not give matching feasible coefficients"
        )
    scales = ["0"] * len(cert["blocks"])
    for i, coefficient in zip(indices, negative_scales):
        scales[i] = str(-coefficient)
    rows = [[h, str(w)] for h, w in zip(hosts, masses) if w]
    witness = json.dumps(rows, separators=(",", ":")).encode()
    record = {
        "source_sha256": basis["source_sha256"],
        "include_perturbation": model,
        "block_scales": scales,
        "stationarity": str(-negative_gamma),
        "target": str(target),
        "witness_sha256": hashlib.sha256(witness).hexdigest(),
    }
    if not free_stationarity:
        record["free_stationarity"] = False
    record["expanded_certificate_sha256"] = hashlib.sha256(
        expand(source, record)
    ).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    (out / "witness.json").write_bytes(witness)
    (out / "optimum.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("basis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    recover(args.source, args.basis, args.output)
