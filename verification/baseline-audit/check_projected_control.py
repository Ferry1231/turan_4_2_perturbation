"""Check an ordinary projected SDP comparison against its own cold-start inputs."""

import argparse
import json
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from compare import read_proof


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(folder, run, primary_proof):
    inputs = json.loads((folder / "inputs.json").read_bytes())
    origin = json.loads((run / "origin.json").read_bytes())
    rounds = inputs["primary_round"]
    if (
        origin["initial_host_masks"] != [0]
        or origin["initial_directions"] != 0
        or origin["perturb"]
        or inputs["perturbation"]
        or origin.get("stationarity", True) != inputs["stationarity"]
    ):
        raise ValueError("Incorrect cold-start or degree settings")
    sources = {
        "source_sha256": run / f"incumbent-{rounds}.json",
        "origin_sha256": run / "origin.json",
        "distribution_sha256": run / "witnesses" / f"round-{rounds}.json",
        "certificate_sha256": primary_proof / "certificate.json",
    }
    if any(inputs[key] != digest(path) for key, path in sources.items()):
        raise ValueError("Projected model inputs differ from the saved primary run")
    provenance = json.loads((primary_proof / "provenance.json").read_bytes())
    if provenance["source_sha256"] != inputs["source_sha256"]:
        raise ValueError("Primary certificate has a different source candidate")
    result = {}
    for mode in ("diagonal", "psd"):
        dest = folder / mode
        proof = read_proof(dest)
        source = json.loads((dest / "provenance.json").read_bytes())
        if (
            proof["perturbation_squares"]
            or digest(dest / "candidate.json") != source["source_sha256"]
        ):
            raise ValueError("Incorrect square families or source candidate")
        if (
            not inputs["stationarity"]
            and json.loads((dest / "certificate.json").read_bytes())["stationarity"]
        ):
            raise ValueError("Nonzero degree term in pure control")
        result[mode] = {
            k: v
            for k, v in proof.items()
            if k in ("sha256", "target", "maximum", "squares")
        }
    for key, field in (
        ("maximum", "exact_maximum_difference"),
        ("target", "published_target_difference"),
    ):
        result[field] = str(
            Fraction(result["diagonal"][key]) - Fraction(result["psd"][key])
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "run", "primary_proof"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.folder, args.run, args.primary_proof), indent=2))
