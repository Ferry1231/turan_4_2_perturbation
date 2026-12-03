"""Compute rational differences between two independently verified certificates."""

import argparse
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path


def read_proof(folder):
    return read_proof_files(
        folder / "certificate.json",
        folder / "verification.log",
        folder / "provenance.json",
    )


def read_proof_files(certificate_path, log_path, provenance=None):
    data = certificate_path.read_bytes()
    digest = sha256(data).hexdigest()
    cert = json.loads(data)
    del data
    lines = log_path.read_text().splitlines()
    if (
        not lines
        or lines[-1] != "PASS"
        or "Certificate SHA-256 " + digest not in lines
        or "Jensen coefficient < 1 verified on all legal five-vertex hosts" not in lines
        or not any(
            line.startswith(
                "raw extensions 13051375 exact rows scored 1313370 maximizer mask "
            )
            for line in lines
        )
    ):
        raise ValueError("Missing exhaustive verification of this certificate")
    if provenance is not None and provenance.exists():
        record = json.loads(provenance.read_bytes())
        if record["certificate_sha256"] != digest:
            raise ValueError("Source record and verified certificate do not match")

    def field(prefix):
        return next(line[len(prefix) :] for line in lines if line.startswith(prefix))

    value, target = field("exact maximum ").split(" verified upper bound ")
    value, target = Fraction(value), Fraction(target)
    if not value <= target == Fraction(*cert["target"]):
        raise ValueError("Maximum row, published bound and certificate target disagree")
    result = {
        "maximum": str(value),
        "target": str(target),
        "sha256": digest,
        "time_ms": int(field("elapsed milliseconds ")),
        "squares": sum(len(b["terms"]) for b in cert["blocks"]),
        "perturbation_squares": sum(
            len(b["terms"]) for b in cert["blocks"] if b["second"]
        ),
    }
    if any(line.startswith("maximum after removing") for line in lines):
        reduced = Fraction(field("maximum after removing perturbation terms "))
        result["fixed_removal_maximum"] = str(reduced)
        result["fixed_removal_difference"] = str(reduced - value)
    return result


def projected_settings(folder, proof, perturb):
    config = json.loads((folder / "inputs.json").read_bytes())
    result = json.loads((folder / "comparison.json").read_bytes())
    journal = [
        json.loads(line)
        for line in (folder / "iterations.jsonl").read_bytes().splitlines()
    ]
    if (
        result["mode"] != "psd"
        or config["perturbation"] is not perturb
        or not config["stationarity"]
        or result["certificate_sha256"] != proof["sha256"]
        or result["target"] != proof["target"]
        or result["source_certificate_sha256"] != config["certificate_sha256"]
        or result["round"] != config["primary_round"]
        or result["source_epochs"] != config["exchange_epochs"]
        or [r["step"] for r in journal] != list(range(result["pricing_steps"]))
        or not 0 < len(journal) <= config["steps"]
    ):
        raise ValueError(
            "Projected proof, exchange source, or pricing journal mismatch"
        )
    settings = {
        k: config[k]
        for k in (
            "primary_round",
            "exchange_epochs",
            "rank",
            "block_limit",
            "grow_rank",
            "rotate_incumbent",
            "steps",
            "stationarity",
        )
    }
    settings["replace_saturated_blocks"] = config.get("replace_saturated_blocks", 0)
    return settings, len(journal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--projected", action="store_true",
                   help="Check matching native SDP budgets and bind the source and final certificates.")
    args = p.parse_args()
    on = read_proof(args.study / "with-root")
    off = read_proof(args.study / "without-root")
    assert off["perturbation_squares"] == 0 and "fixed_removal_maximum" in on
    report = {
        "with_root": on,
        "without_root": off,
        "achieved_maximum_difference": str(
            Fraction(off["maximum"]) - Fraction(on["maximum"])
        ),
        "rounded_target_difference": str(Fraction(off["target"]) - Fraction(on["target"])),
    }
    if args.projected:
        settings, on_steps = projected_settings(args.study / "with-root", on, True)
        other, off_steps = projected_settings(args.study / "without-root", off, False)
        if settings != other:
            raise ValueError("The projected arms use different solver budgets or settings")
        report.update(shared_settings=settings, completed_steps={"with-root": on_steps, "without-root": off_steps})
    args.output.write_text(json.dumps(report, indent=2) + "\n")
