"""Bind a projected SDP or diagonal correction to an independently verified cold exchange."""

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from compare import read_proof


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as data:
        for part in iter(lambda: data.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def compare(run, source, dest, mode):
    inputs = json.loads((dest / "inputs.json").read_bytes())
    lineage = json.loads((source / "lineage.json").read_bytes())
    origin = json.loads((run / "origin.json").read_bytes())
    rounds = inputs["primary_round"]
    if (
        origin["initial_host_masks"] != [0]
        or origin["initial_directions"] != 0
        or origin["perturb"] != inputs["perturbation"]
        or origin.get("stationarity", True) != inputs["stationarity"]
        or inputs["exchange_epochs"] != lineage["epochs"]
        or rounds != lineage["primary_round"]
    ):
        raise ValueError("Incompatible model settings or exchange checkpoint")
    sources = {
        "origin_sha256": run / "origin.json",
        "incumbent_sha256": run / f"incumbent-{rounds}.json",
        "witness_sha256": run / "witnesses" / f"round-{rounds}.json",
        "candidate_sha256": source / "candidate.json",
    }
    if any(digest(path) != lineage[key] for key, path in sources.items()):
        raise ValueError("Changed source or primary cold run")
    before, after = read_proof(source), read_proof(dest)
    original = json.loads((source / "provenance.json").read_bytes())
    new = json.loads((dest / "provenance.json").read_bytes())
    if (
        inputs["origin_sha256"] != lineage["origin_sha256"]
        or inputs["source_sha256"] != lineage["candidate_sha256"]
        or inputs["source_sha256"] != original["source_sha256"]
        or inputs["distribution_sha256"] != digest(source / "witness/distribution.json")
        or inputs["certificate_sha256"] != before["sha256"]
        or new["source_sha256"] != digest(dest / "candidate.json")
        or new["source_file"] != mode + ".json"
        or bool(after["perturbation_squares"]) != origin["perturb"]
    ):
        raise ValueError("Candidate, source witness or exact certificate has changed")
    journal = [
        json.loads(row, parse_float=Fraction)
        for row in (dest / "iterations.jsonl").read_bytes().splitlines()
    ]
    if [r["step"] for r in journal] != list(range(len(journal))) or not 0 < len(
        journal
    ) <= inputs["steps"]:
        raise ValueError("Invalid pricing journal")
    last = journal[-1][mode]["best"]
    candidate = json.loads((dest / "candidate.json").read_bytes(), parse_float=Fraction)
    if (
        Fraction(candidate["upper"]) != last
        or candidate["iteration"] != rounds
        or candidate["aux"] != [9, 16]
        or abs(last - Fraction(after["maximum"])) > Fraction(1, 10**8)
    ):
        raise ValueError("The final journal does not match the candidate and its proof")
    if mode == "psd":
        residual = json.loads((dest / "numerical-residuals.json").read_bytes())
        if (
            residual["candidate_sha256"] != new["source_sha256"]
            or residual["distribution_sha256"] != digest(dest / "distribution.json")
            or journal[residual["step"]][mode]["best"] != last
        ):
            raise ValueError(
                "PSD host distribution or best step differs from the saved solution"
            )
    return {
        "round": rounds,
        "source_epochs": lineage["epochs"],
        "pricing_steps": len(journal),
        "mode": mode,
        "source_certificate_sha256": before["sha256"],
        "certificate_sha256": after["sha256"],
        "source_target": before["target"],
        "target": after["target"],
        "exact_maximum": after["maximum"],
        "target_reduction": str(Fraction(before["target"]) - Fraction(after["target"])),
        "maximum_reduction": str(
            Fraction(before["maximum"]) - Fraction(after["maximum"])
        ),
        "squares": after["squares"],
        "perturbation_squares": after["perturbation_squares"],
    }


def compare_modes(run, source, dest):
    diagonal = dest / "diagonal"
    for name in ("inputs.json", "iterations.jsonl"):
        if (dest / name).read_bytes() != (diagonal / name).read_bytes():
            raise ValueError(
                "The diagonal and full PSD proofs use different pricing runs"
            )
    psd = compare(run, source, dest, "psd")
    diag = compare(run, source, diagonal, "diagonal")
    return {
        "round": psd["round"],
        "source_epochs": psd["source_epochs"],
        "pricing_steps": psd["pricing_steps"],
        "source_certificate_sha256": psd["source_certificate_sha256"],
        "diagonal_certificate_sha256": diag["certificate_sha256"],
        "psd_certificate_sha256": psd["certificate_sha256"],
        "diagonal_target": diag["target"],
        "psd_target": psd["target"],
        "attained_target_difference": str(
            Fraction(diag["target"]) - Fraction(psd["target"])
        ),
        "attained_maximum_difference": str(
            Fraction(diag["exact_maximum"]) - Fraction(psd["exact_maximum"])
        ),
    }


def compare_budgets(short, long):
    """Check that changing the step budget preserves the shared numerical trajectory."""
    def journal(folder):
        return [json.loads(r, parse_float=Fraction) for r in (folder / "iterations.jsonl").read_bytes().splitlines()]

    summary = {}
    for arm in ("without-root", "with-root"):
        a, b = short / arm, long / arm
        earlier, later = (json.loads((p / "inputs.json").read_bytes()) for p in (a, b))
        n, m = earlier.pop("steps"), later.pop("steps")
        left, right = journal(a), journal(b)
        if (earlier != later or not 0 < n < m or len(left) != n
                or not n <= len(right) <= m or right[:n] != left):
            raise ValueError("The budgets, inputs or complete pricing journals do not form a matched prefix")
        proofs = []
        for folder, records in ((a, left), (b, right)):
            proof = read_proof(folder)
            record = json.loads((folder / "comparison.json").read_bytes())
            if (record["pricing_steps"] != len(records)
                    or record["certificate_sha256"] != proof["sha256"]
                    or record["exact_maximum"] != proof["maximum"]
                    or record["source_certificate_sha256"] != earlier["certificate_sha256"]):
                raise ValueError("The exact certificate differs from the pricing comparison")
            proofs.append(proof)
        if len(right) == n and proofs[0]["sha256"] != proofs[1]["sha256"]:
            raise ValueError("Equal-length identical histories produced different exact certificates")
        summary[arm] = {
            "short_budget": n, "long_budget": m,
            "identical_complete_steps": n, "extra_steps": len(right) - n,
            "source_certificate_sha256": earlier["certificate_sha256"],
            "short_certificate_sha256": proofs[0]["sha256"],
            "long_certificate_sha256": proofs[1]["sha256"],
            "exact_maximum_reduction": str(Fraction(proofs[0]["maximum"]) - Fraction(proofs[1]["maximum"])),
            "target_reduction": str(Fraction(proofs[0]["target"]) - Fraction(proofs[1]["target"])),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if len(sys.argv) > 1 and sys.argv[1] == "--budgets":
        parser.add_argument("--budgets", nargs=2, type=Path, required=True, metavar=("SHORT", "LONG"))
        print(json.dumps(compare_budgets(*parser.parse_args().budgets), indent=2))
        sys.exit(0)
    for name in ("run", "source", "result"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=("psd", "diagonal", "both"), default="psd")
    args = parser.parse_args()
    result = (compare_modes(args.run, args.source, args.result) if args.mode == "both"
              else compare(args.run, args.source, args.result, args.mode))
    print(json.dumps(result, indent=2))
