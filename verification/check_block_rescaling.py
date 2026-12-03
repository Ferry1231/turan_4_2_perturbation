"""Check a lower bound for independently rescaling the Gram blocks of a fixed certificate."""

import argparse
import hashlib
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from independent_verify import build, read_distribution, triples, validate


def block_values(cert, block, hosts):
    common, [(lookup, plans)], [(dimension, table)] = build({**cert, "blocks": [block]})
    values = []
    for mask in hosts:
        score = 0
        for projections, pairs, outside in plans:
            ids = [lookup[project(mask)] for project in projections]
            if ids[0] < 0:
                continue
            assert all(0 <= i < dimension for i in ids)
            entries = (table[ids[i] * dimension + ids[j]] for i, j in pairs)
            if outside:
                edge = int(bool(mask & outside))
                score += sum(entry[edge] for entry in entries)
            else:
                score += sum(entries)
        values.append(score)
    return common, values


def degree_coefficient(mask):
    present = [set(t) for j, t in enumerate(triples(7)) if mask >> j & 1]
    meetings = [len(e & f) for e, f in combinations(present, 2)]
    return Fraction(9 * meetings.count(0) - 2 * meetings.count(1), 210)


def check(certificate, witness, include_perturbation=False, *, free_stationarity=True):
    if not __debug__:
        raise RuntimeError("The certificate validator requires assertions enabled")
    data = certificate.read_bytes()

    def reject(value):
        raise ValueError(f"Non-integer certificate value: {value}")

    cert = json.loads(data, parse_float=reject, parse_constant=reject)
    validate(cert)
    rows, weights, denominator, digest = read_distribution(witness)
    if min(weights) < 0 or sum(weights) != 1:
        raise ArithmeticError("The witness must be a probability distribution")
    hosts = [h for h, _ in rows]
    station = sum(mass * degree_coefficient(h) for h, mass in zip(hosts, weights))
    if free_stationarity and station != 0:
        raise ArithmeticError("Nonzero degree-stationarity moment")
    density = sum(w * h.bit_count() for h, w in zip(hosts, weights)) / 35
    units = [w.numerator * (denominator // w.denominator) for w in weights]
    moments = []
    for block in cert["blocks"]:
        if block["second"] and not include_perturbation:
            continue
        common, values = block_values(cert, block, hosts)
        total = sum(value * unit for value, unit in zip(values, units))
        expectation = Fraction(total, common * denominator)
        if expectation < 0:
            raise ArithmeticError("A frozen block has a negative moment")
        moments.append(
            {
                "block": [block[k] for k in ("s", "l", "root")],
                **({"perturbation": block["second"]} if include_perturbation else {}),
                "moment": str(expectation),
            }
        )
    result = {
        "certificate_sha256": hashlib.sha256(data).hexdigest(),
        "witness_sha256": digest,
        "support": len(hosts),
        "mass": str(sum(weights)),
        "stationarity": str(station),
        (
            "all_block_moments" if include_perturbation else "ordinary_block_moments"
        ): moments,
        (
            "restricted_augmented_lower_bound"
            if include_perturbation
            else "restricted_ordinary_lower_bound"
        ): str(density),
        "augmented_certificate_target": str(Fraction(*cert["target"])),
    }
    if not free_stationarity:
        result["free_stationarity"] = False
        result["source_target"] = result.pop("augmented_certificate_target")
    if not include_perturbation and free_stationarity:
        result["lower_bound_on_restricted_difference"] = str(
            density - Fraction(*cert["target"])
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("witness", type=Path)
    parser.add_argument("--include-perturbation", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            check(args.certificate, args.witness, args.include_perturbation), indent=2
        )
    )
