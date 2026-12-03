"""Enforce exact degree stationarity by a transfer between equally dense declared hosts."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from check_block_rescaling import degree_coefficient
from independent_verify import read_distribution


def transfer(proof, donor, receiver):
    source = proof / "distribution.json"
    rows, weights, _, digest = read_distribution(source)
    working = json.loads((proof / "column-audit.json").read_bytes())
    declared = (proof / "declared-hosts.json").read_bytes()
    model = json.loads((proof / "recipe.json").read_bytes(), parse_float=Fraction)
    masses = {h: w for (h, _), w in zip(rows, weights)}
    if (digest != working["distribution_sha256"] or sha256(declared).hexdigest() != working["declared_sha256"]
            or working["state_sha256"] != model["state_sha256"] or donor not in masses or receiver not in masses
            or not {donor, receiver} <= set(json.loads(declared)) or donor.bit_count() != receiver.bit_count()
            or Fraction(working["trace_slack"]) != 0 or not working["within_tolerance"]):
        raise ValueError("Expected two supported equal-density hosts in the verified working model")
    degree = {h: degree_coefficient(h) for h in masses}
    moment = sum(w*degree[h] for h, w in masses.items())
    density = sum(w*h.bit_count() for h, w in masses.items())/35
    if moment != Fraction(working["stationarity"]) or density != Fraction(model["working_objective"]):
        raise ArithmeticError("The original degree or edge moment differs from its record")
    moved = moment / (degree[donor]-degree[receiver])
    if not 0 < moved <= masses[donor]:
        raise ValueError("Transfer requires more nonnegative mass than the donor supplies")
    masses[donor] -= moved
    masses[receiver] += moved
    if (min(masses.values()) < 0 or sum(masses.values()) != 1 or sum(w*degree[h] for h,w in masses.items())
            or sum(w*h.bit_count() for h,w in masses.items()) != 35*density):
        raise ArithmeticError("The transfer failed an exact affine constraint")
    data = (json.dumps([[h, str(w)] for h,w in sorted(masses.items()) if w], separators=(",", ":"))+"\n").encode()
    # A retained column is scaled by at least its maximum absolute coefficient
    # on the declared hosts. Its scaled expectation changes by at most 2*moved.
    bound = Fraction(working["scaled_violation_upper_bound"])+2*moved
    if bound >= Fraction(1, 10**7):
        raise ArithmeticError("The transfer exceeds the working residual threshold")
    return data, dict(source_sha256=digest, distribution_sha256=sha256(data).hexdigest(),
                      declared_sha256=working["declared_sha256"], state_sha256=working["state_sha256"],
                      donor=donor, receiver=receiver, common_edges=donor.bit_count(),
                      donor_degree=str(degree[donor]), receiver_degree=str(degree[receiver]),
                      moved_mass=str(moved), original_degree=str(moment), final_degree="0",
                      mass="1", density=str(density), checked_columns=working["checked_columns"],
                      scaled_violation_upper_bound=str(bound))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof", type=Path)
    parser.add_argument("donor", type=int)
    parser.add_argument("receiver", type=int)
    parser.add_argument("distribution", type=Path)
    args = parser.parse_args()
    data, report = transfer(args.proof, args.donor, args.receiver)
    args.distribution.write_bytes(data)
    print(json.dumps(report, indent=2))
