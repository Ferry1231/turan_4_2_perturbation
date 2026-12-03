"""Enclose the optimum of a finite trace-capped working LP by exact weak duality."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_dual_rounding import check as check_rounding
from check_working_columns import audit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from export_working_dual import expand
from compare import read_proof


def restore_exchange(primary, proof, exchange, destination, projected=None):
    capture = json.loads((proof / "capture.json").read_bytes(), parse_float=Fraction)
    lineage = json.loads((exchange / "lineage.json").read_bytes())
    incumbent = exchange / "candidate.json"
    source = (primary / "state.json").read_bytes()
    origin = primary / "origin.json"
    if (sha256(source).hexdigest() != capture["source_state_sha256"]
            or lineage != capture["exchange_lineage"] or lineage["primary_round"] != capture["round"]
            or sha256(origin.read_bytes()).hexdigest() != lineage["origin_sha256"]
            or sha256(incumbent.read_bytes()).hexdigest() != lineage["candidate_sha256"]):
        raise ValueError("The exchange and primary state do not match the priced checkpoint")
    if (projected is not None) != ("projected_certificate_sha256" in capture):
        raise ValueError("A projected capture requires its projected proof directory")
    if projected is not None:
        inputs = (projected / "inputs.json").read_bytes()
        config = json.loads(inputs)
        parent = read_proof(projected)
        if (sha256(inputs).hexdigest() != capture["projected_inputs_sha256"]
                or parent["sha256"] != capture["projected_certificate_sha256"]
                or config["source_sha256"] != lineage["candidate_sha256"]
                or config["origin_sha256"] != lineage["origin_sha256"]
                or config["certificate_sha256"] != read_proof(exchange)["sha256"]):
            raise ValueError("Projected source or cold-exchange provenance mismatch")
        incumbent = projected / "candidate.json"
    if sha256(incumbent.read_bytes()).hexdigest() != capture["incumbent_sha256"]:
        raise ValueError("The priced aggregate candidate has changed")
    reference_bytes = (proof / "finite-optimum/aggregate-reference.json").read_bytes().strip()
    reference = json.loads(reference_bytes, parse_float=Fraction)
    # Native captures serialize the aggregate pointer as the final field.
    # Replace only its literal bytes to preserve every decimal coefficient.
    marker = b',"incumbent_checkpoint":'
    boundary = source.rfind(marker)
    if boundary < 0 or not source.endswith(b"}"):
        raise ValueError("Missing final aggregate pointer in the captured state")
    boundary += len(marker)
    previous = json.loads(source[boundary:-1], parse_float=Fraction)
    primary_capture = json.loads((primary / "capture.json").read_bytes(), parse_float=Fraction)
    if (reference["slot"] != capture["slot"] or reference["maximum"] != capture["maximum"]
            or primary_capture["round"] != capture["round"] or previous["slot"] != primary_capture["slot"]
            or primary_capture["state_sha256"] != capture["source_state_sha256"]):
        raise ValueError("The replacement aggregate is inconsistent with the capture")
    prefix = memoryview(source)[:boundary]
    suffix = reference_bytes + b"}"
    digest = sha256(prefix)
    digest.update(suffix)
    if digest.hexdigest() != capture["state_sha256"]:
        raise ValueError("Restoring the aggregate did not reproduce the priced state")
    with (destination / "state.json").open("wb") as stream:
        stream.write(prefix)
        stream.write(suffix)
    for name, path in (("capture.json", proof / "capture.json"), ("origin.json", origin),
                       (f".incumbent-{capture['slot']}.json", incumbent)):
        (destination / name).symlink_to(path.resolve())


def enclose(checkpoint, distribution, proof, catalog, workers):
    rounding = check_rounding(proof)
    recipe = proof / "recipe.json"
    candidate = expand(checkpoint, recipe)
    data = (json.dumps(candidate, separators=(",", ":")) + "\n").encode()
    if sha256(data).hexdigest() != rounding["candidate_sha256"]:
        raise ValueError("The full-catalogue dual does not expand from the retained columns")
    del data, candidate
    # The primal is chosen independently of the dual. Their common LP is bound
    # by the captured columns, declared hosts, trace cap and degree equality.
    record = audit(checkpoint, distribution, proof / "declared-hosts.json",
                   proof / "scale-hosts.json", proof / "dual.json", catalog,
                   workers, Fraction(1, 10**7), independent_primal=True)
    lower = Fraction(record["feasible_primal_objective"])
    upper = Fraction(rounding["unrounded_maximum_upper"])
    if upper < lower:
        raise ValueError("The independently feasible primal and dual violate weak duality")
    return dict(state_sha256=record["state_sha256"], declared_sha256=record["declared_sha256"],
                distribution_sha256=record["distribution_sha256"], candidate_sha256=rounding["candidate_sha256"],
                certificate_sha256=rounding["certificate_sha256"], declared_hosts=record["declared_hosts"],
                retained_columns=record["checked_columns"], degree_moment=record["stationarity"],
                density=record["density"], trace_slack=record["feasible_trace_slack"],
                dual_trace=record["dual_trace"], trace_cap=record["trace_cap"],
                finite_optimum_lower=str(lower), finite_optimum_upper=str(upper),
                width=str(upper-lower), width_below_1e_minus_7=upper-lower < Fraction(1, 10**7))


def residuals(checkpoint, distribution, proof, catalog, workers, physical_path):
    """Combine a replayed full-spectrum audit with exact retained-column bounds."""
    physical = json.loads(physical_path.read_bytes())
    envelope = json.loads((proof / "finite-optimum/enclosure.json").read_bytes())
    columns = audit(checkpoint, distribution, proof / "declared-hosts.json",
                    proof / "scale-hosts.json", proof / "dual.json", catalog,
                    workers, Fraction(1, 10**7), independent_primal=True)
    if (not physical["within_tolerance"] or not physical["spectrum"]["all_above_bound"]
            or physical["distribution_sha256"] != columns["distribution_sha256"]
            or physical["spectrum"]["distribution_sha256"] != columns["distribution_sha256"]
            or physical["certificate_sha256"] != envelope["certificate_sha256"]
            or physical["density"] != columns["density"]
            or envelope["state_sha256"] != columns["state_sha256"]
            or envelope["declared_sha256"] != columns["declared_sha256"]):
        raise ValueError("The physical and working audits refer to different verified inputs")
    density = Fraction(physical["density"])
    lower, upper = (Fraction(envelope[k]) for k in ("finite_optimum_lower", "finite_optimum_upper"))
    if lower > upper:
        raise ValueError("Invalid lower and upper endpoints")
    physical_scalars = list(map(Fraction, physical["scalar_residuals"].values()))
    gap = max(abs(density-lower), abs(density-upper))
    maximum = max(*physical_scalars, -Fraction(physical["spectrum"]["strict_lower_bound"]),
                  gap, Fraction(columns["scaled_violation_upper_bound"]),
                  Fraction(columns["dual_trace_violation"]))
    return dict(physical_report_sha256=sha256(physical_path.read_bytes()).hexdigest(),
                certificate_sha256=physical["certificate_sha256"], working_columns=columns,
                working_optimum_distance_upper=str(gap), joint_residual_upper=str(maximum),
                certifies_below_1e_minus_7=maximum < Fraction(1, 10**7),
                scalar_at_or_above_1e_minus_7=any(v >= Fraction(1, 10**7) for v in physical_scalars))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "distribution", "proof", "catalog"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--exchange", type=Path, help="Restore the priced state from the primary checkpoint and its archived spectral exchange.")
    parser.add_argument("--projected", type=Path, help="Use the projected certificate that supplied the priced aggregate.")
    parser.add_argument("--physical-residuals", type=Path,
                        help="Combine a verified physical report and the archived finite LP enclosure with this distribution's working-column residuals.")
    args = parser.parse_args()
    if args.projected is not None and args.exchange is None:
        parser.error("--projected requires its source --exchange")
    with TemporaryDirectory() as directory:
        checkpoint = args.checkpoint
        if args.exchange is not None:
            checkpoint = Path(directory)
            restore_exchange(args.checkpoint, args.proof, args.exchange, checkpoint, args.projected)
        inputs = checkpoint, args.distribution, args.proof, args.catalog, args.workers
        result = (residuals(*inputs, args.physical_residuals) if args.physical_residuals
                  else enclose(*inputs))
        print(json.dumps(result, indent=2))
