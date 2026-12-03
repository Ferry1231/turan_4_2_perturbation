"""Bind an ordinary exchange certificate to the primary run with the same degree setting."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from compare import read_proof


def check(primary, exchange, stationary_primary_proof=None):
    origin = json.loads((primary / "origin.json").read_bytes())
    stationary = stationary_primary_proof is not None
    if (origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0 or origin["perturb"]
            or origin.get("stationarity", True) != stationary):
        raise ValueError("The cold ordinary run has the wrong degree setting")
    lineage = json.loads((exchange / "lineage.json").read_bytes())
    rounds = lineage["primary_round"]
    sources = {"origin_sha256": primary / "origin.json",
               "incumbent_sha256": primary / f"incumbent-{rounds}.json",
               "witness_sha256": primary / "witnesses" / f"round-{rounds}.json",
               "candidate_sha256": exchange / "candidate.json"}
    if any(sha256(p.read_bytes()).hexdigest() != lineage[k] for k, p in sources.items()):
        raise ValueError("The saved inputs differ from the exchange lineage")
    proof = read_proof(exchange)
    provenance = json.loads((exchange / "provenance.json").read_bytes())
    cert = json.loads((exchange / "certificate.json").read_bytes())
    if (provenance["source_sha256"] != lineage["candidate_sha256"] or proof["perturbation_squares"]
            or (not stationary and cert["stationarity"])):
        raise ValueError("The exchange certificate has unexpected terms or provenance")
    epochs = [json.loads(line) for line in (exchange / "exchanges.jsonl").read_text().splitlines()]
    completed = [e for e in epochs if "achieved" in e]
    if ([e["epoch"] for e in completed] != list(range(1, lineage["epochs"] + 1))
            or (not stationary and any(e["stationarity"] for e in completed))):
        raise ValueError("Incomplete or inconsistent exchange log")
    primary_proof = stationary_primary_proof or primary
    reference = read_proof(primary_proof)
    primary_provenance = json.loads((primary_proof / "provenance.json").read_bytes())
    if primary_provenance["source_sha256"] != lineage["incumbent_sha256"]:
        raise ValueError("The primary proof certifies a different incumbent")
    gain = Fraction(reference["target"]) - Fraction(proof["target"])
    return dict(primary_round=rounds, epochs=lineage["epochs"], primary_target=reference["target"],
                exchanged_target=proof["target"], exact_host_maximum=proof["maximum"],
                gain=str(gain), ordinary_squares=proof["squares"], certificate_sha256=proof["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("exchange", type=Path)
    parser.add_argument("--stationary-primary-proof", type=Path,
                        help="Check the degree-stationary run against this matching primary proof.")
    args = parser.parse_args()
    print(json.dumps(check(args.primary, args.exchange, args.stationary_primary_proof), indent=2))
