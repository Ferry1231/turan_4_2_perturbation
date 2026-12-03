"""Bound the retained trace required to reproduce a separated unit-trace square."""

import argparse
import json
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_rayleigh import check


def compare(witness, ray):
    envelope = json.loads((witness / "enclosure.json").read_bytes())
    result = check(witness / "distribution.json", ray)
    if (
        result["distribution_sha256"] != envelope["distribution_sha256"]
        or Fraction(result["density"]) != Fraction(envelope["density"])
        or Fraction(result["mass"]) != 1
        or Fraction(result["minimum_mass"]) < 0
        or Fraction(result["stationarity"])
        or Fraction(envelope["degree_moment"])
    ):
        raise ValueError(
            "The separated square and the finite lower bound need the same stationary law"
        )
    cap, slack = (Fraction(envelope[k]) for k in ("trace_cap", "trace_slack"))
    if (
        cap <= 0
        or slack < 0
        or Fraction(envelope["density"]) - slack
        != Fraction(envelope["finite_optimum_lower"])
    ):
        raise ValueError("Inconsistent finite working lower bound")
    q = Fraction(result["rayleigh_quotient"])
    if q >= 0:
        raise ValueError("The proposed direction is not violated on this witness")
    # For any old nonnegative combination with total trace T and any degree
    # multiplier, E[old] >= -T * slack / cap. The unit-trace new row has mean q.
    required = (-q * cap / slack) if slack else None
    return {
        "enclosure_sha256": sha256(
            (witness / "enclosure.json").read_bytes()
        ).hexdigest(),
        "state_sha256": envelope["state_sha256"],
        "distribution_sha256": result["distribution_sha256"],
        "ray_sha256": result["ray_sha256"],
        "block": result["block"],
        "unit_trace_square_expectation": str(q),
        "maximum_old_violation_per_unit_trace": str(slack / cap),
        "necessary_old_trace_per_unit_new_trace": str(required)
        if required is not None
        else None,
        "excluded_at_every_old_trace": not slack,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("witness", type=Path)
    parser.add_argument("ray", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.witness, args.ray), indent=2))
