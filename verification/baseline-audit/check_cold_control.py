"""Check the ordinary degree-stationary and station-free certificates at equal round count."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from compare import read_proof


def check(run, folder, stationary, rounds=50):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    candidate = run / f"incumbent-{rounds}.json"
    proof = read_proof(folder)
    src = json.loads((folder / "provenance.json").read_bytes())
    assert src["source_file"] == candidate.name
    assert 0 < src["solution_iteration"] <= rounds
    assert sha256(candidate.read_bytes()).hexdigest() == src["source_sha256"]
    origin = json.loads((run / "origin.json").read_bytes())
    assert origin["initial_host_masks"] == [0] and origin["initial_directions"] == 0
    assert origin["perturb"] is False and origin["stationarity"] is False
    old = read_proof(stationary)
    c = json.loads((folder / "certificate.json").read_bytes())
    reference = json.loads((stationary / "certificate.json").read_bytes())
    assert c["stationarity"] == 0 and reference["stationarity"] != 0
    assert all(b["second"] is False for f in (c, reference) for b in f["blocks"])
    journal = [
        json.loads(x) for x in (run / "iterations.jsonl").read_text().splitlines()
    ]
    assert len(journal) == rounds and [x["iteration"] for x in journal] == list(
        range(1, rounds + 1)
    )
    assert journal[0]["hosts"] == 1 and journal[0]["directions"] == 0
    assert abs(
        Fraction(proof["maximum"]) - Fraction(str(journal[-1]["incumbent"]))
    ) < Fraction(1, 10**8)
    for item in (proof, old):
        del item["time_ms"]
    return dict(
        rounds=rounds,
        origin_sha256=sha256((run / "origin.json").read_bytes()).hexdigest(),
        station_free_candidate_sha256=src["source_sha256"],
        station_free=proof,
        stationary=old,
        attained_target_difference=str(
            Fraction(proof["target"]) - Fraction(old["target"])
        ),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("run", "proof", "stationary"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--rounds", type=int, default=50)
    a = parser.parse_args()
    print(json.dumps(check(a.run, a.proof, a.stationary, a.rounds), indent=2))
