"""Bind the publication tables to the cold origins, rational proofs and residual checks."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from compare import read_proof_files


def read(path):
    return json.loads(path.read_bytes())


def summarize():
    rows = {}
    for name in ("r700-standard", "r700-stationary", "r700-augmented",
                 "r950-without-root", "r950-with-root"):
        folder = HERE / name
        certificate = folder / "certificate.json"
        row = read_proof_files(certificate, folder / "fresh.log", folder / "provenance.json")
        del row["time_ms"]
        origin = read(folder / "origin.json")
        augmented = name in ("r700-augmented", "r950-with-root")
        stationary = name != "r700-standard"
        cert = read(certificate)
        gamma = Fraction(cert["stationarity"], cert["den"])
        del cert
        if (origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0
                or origin["aux"] != [9, 16] or origin["perturb"] != augmented
                or origin.get("stationarity", True) != stationary
                or bool(gamma) != stationary or bool(row["perturbation_squares"]) != augmented):
            raise ValueError(f"Cold origin and certificate disagree in {name}")
        row["degree_multiplier"] = str(gamma)
        journal = [json.loads(line)["iteration"] for line in (folder / "primary.jsonl").read_bytes().splitlines()]
        rounds = 950 if name.startswith("r950") else 700
        if journal != list(range(1, rounds + 1)):
            raise ValueError(f"Incomplete primary journal in {name}")
        if rounds == 950:
            law = sha256((folder / "distribution.json").read_bytes()).hexdigest()
            r = read(folder / "physical.json")
            spectrum = r["spectrum"]
            scalars = {k: Fraction(v) for k, v in r["scalar_residuals"].items()}
            upper = Fraction(r["tolerance"])
            block_count = 39 if augmented else 35
            blocks = spectrum["blocks"]
            keys = {(b["root_size"], b["flag_size"], b["root_mask"], b["perturbation"]) for b in blocks}
            if (r["certificate_sha256"] != row["sha256"] or r["published_target"] != row["target"]
                    or r["certificate_maximum"] != row["maximum"]
                    or r["distribution_sha256"] != law or spectrum["distribution_sha256"] != law
                    or not r["within_tolerance"] or not spectrum["all_above_bound"]
                    or len(keys) != len(blocks) or len(keys) != block_count
                    or Fraction(spectrum["strict_lower_bound"]) != -upper
                    or any(Fraction(b["positive_residual_margin"]) <= 0 for b in blocks)
                    or any(scalars[k] for k in ("stationarity", "negative_mass", "probability_sum"))
                    or not Fraction(1, 10**7) < scalars["sum_absolute_block_pairings"] <= max(scalars.values()) < upper):
                raise ValueError(f"Inconsistent exact residual bounds in {name}")
            row["physical_residual_lower"] = str(max(scalars.values()))
            row["physical_residual_upper"] = str(upper)
            row["distribution_sha256"] = law
            row["physical_blocks"] = block_count
        rows[name] = row

    def difference(first, second):
        return str(Fraction(rows[first]["target"]) - Fraction(rows[second]["target"]))

    return dict(certificates=rows, r700_stationarity_gain=difference("r700-standard", "r700-stationary"),
                r700_four_root_gain=difference("r700-stationary", "r700-augmented"),
                r950_attained_difference=difference("r950-without-root", "r950-with-root"))


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
