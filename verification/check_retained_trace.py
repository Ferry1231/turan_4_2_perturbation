"""Bound the trace needed to reach a later target using a fixed set of working columns."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from compare import read_proof


def compare(priced, witness, later):
    source_proof = read_proof(priced)
    later_proof = read_proof(later)
    record = json.loads((witness / "enclosure.json").read_bytes())
    distribution = (witness / "distribution.json").read_bytes()
    if (record["certificate_sha256"] != source_proof["sha256"]
            or record["distribution_sha256"] != sha256(distribution).hexdigest()
            or record["state_sha256"] != json.loads((priced / "capture.json").read_bytes())["state_sha256"]
            or bool(source_proof["perturbation_squares"]) != bool(later_proof["perturbation_squares"])):
        raise ValueError("Inconsistent proof, fixed-column witness or model arm")
    data = (later / "certificate.json").read_bytes()
    if sha256(data).hexdigest() != later_proof["sha256"]:
        raise ValueError("The later certificate changed during comparison")
    cert = json.loads(data)
    if cert["aux"] != [9, 16]:
        raise ValueError("The comparison uses the fixed auxiliary 9/16")
    # Same trace convention as the working LP: the trace of each normalized
    # rank-one generator is its squared Euclidean norm, before root averaging.
    trace = sum(Fraction(w * sum(x*x for x in v), cert["den"] * max(map(abs, v))**2)
                for block in cert["blocks"] for w, v in block["terms"])
    density, slack, cap = (Fraction(record[k]) for k in ("density", "trace_slack", "trace_cap"))
    target = Fraction(later_proof["target"])
    if (Fraction(record["degree_moment"]) or slack < 0 or cap <= 0 or trace <= 0
            or density - slack != Fraction(record["finite_optimum_lower"])):
        raise ValueError("Invalid fixed-column lower-bound record")
    # m_i >= -slack * trace_i / cap, hence E[score] >= density - slack * T / cap.
    lower = density - slack * trace / cap
    if lower <= target:
        raise ArithmeticError("The supplied witness does not separate the later target at this trace")
    return dict(state_sha256=record["state_sha256"], distribution_sha256=record["distribution_sha256"],
                later_certificate_sha256=later_proof["sha256"], retained_columns=record["retained_columns"],
                later_target=str(target), later_trace=str(trace), density=str(density),
                slack_per_unit_trace=str(slack / cap), lower_at_later_trace=str(lower),
                gap_at_later_trace=str(lower - target),
                necessary_trace_to_attain_target=str((density - target)*cap/slack) if slack else None,
                excluded_at_every_trace=slack == 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("priced", "witness", "later"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.priced, args.witness, args.later), indent=2))
