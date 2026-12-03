"""Re-solve a cold working LP with its own certified spectral-exchange incumbent."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

from audit_working_master import sha
from compare import read_proof
from price_working_hosts import solve
from search import Incumbent, Seven, atomic


def prepare(model_dir, run, checkpoint, exchange, out, projected=None):
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    origin = json.loads((run / "origin.json").read_bytes())
    lineage = json.loads((exchange / "lineage.json").read_bytes())
    epoch = json.loads((exchange / "epoch.json").read_bytes())
    provenance = json.loads((exchange / "provenance.json").read_bytes())
    proof = read_proof(exchange)
    round_number = capture["round"]
    slot = capture["slot"]
    source = exchange / "candidate.json"
    if not (
        origin["initial_host_masks"] == [0] and origin["initial_directions"] == 0
        and slot in (0, 1)
        and round_number == lineage["primary_round"] == provenance["solution_iteration"]
        and epoch["epoch"] == lineage["epochs"]
        and sha(run / "origin.json") == sha(checkpoint / "origin.json") == lineage["origin_sha256"]
        and sha(checkpoint / "state.json") == capture["state_sha256"]
        and sha(checkpoint / f".incumbent-{slot}.json") == capture["incumbent_sha256"]
        == lineage["incumbent_sha256"] == sha(run / f"incumbent-{round_number}.json")
        and lineage["witness_sha256"] == sha(run / "witnesses" / f"round-{round_number}.json")
        and sha(source) == lineage["candidate_sha256"] == provenance["source_sha256"]
        and proof["sha256"] == provenance["certificate_sha256"]
    ):
        raise ValueError("The exchange and the committed working model have different origins")
    expected_maximum = epoch["achieved"]
    correction = {}
    if projected is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
        from check_projected_exchange import compare
        from fractions import Fraction
        checked = compare(run, exchange, projected, "psd")
        if checked != json.loads((projected / "comparison.json").read_bytes()):
            raise ValueError("The projected checkpoint differs from its archived comparison")
        source = projected / "candidate.json"
        expected_maximum = float(Fraction(checked["exact_maximum"]))
        correction = {"projected_certificate_sha256": checked["certificate_sha256"],
                      "projected_inputs_sha256": sha(projected / "inputs.json")}
    state = json.loads((checkpoint / "state.json").read_bytes())
    if (state["origin"] != origin or state["iteration"] != round_number
            or state["incumbent_checkpoint"]["slot"] != slot):
        raise ValueError("The captured round does not match the working model")
    model = Seven(model_dir, origin["perturb"], stationarity=origin.get("stationarity", True))
    shutil.copyfile(source, out / "best.json")
    replacement = Incumbent(model, out / "best.json").checkpoint(round_number)
    if not (replacement["trace"] <= state["trace_limit"]
            and abs(replacement["maximum"] - expected_maximum) < 1e-11
            and replacement["maximum"] < capture["maximum"]):
        raise ValueError("The exchange failed the trace-cap or host-score check")
    state["incumbent_checkpoint"] = replacement
    atomic(out / "state.json", state)
    shutil.copyfile(run / "origin.json", out / "origin.json")
    slot = replacement["slot"]
    atomic(out / "capture.json", dict(
        round=round_number, slot=slot, maximum=replacement["maximum"],
        state_sha256=sha(out / "state.json"), incumbent_sha256=sha(source),
        scores_sha256=sha(out / f".scores-{slot}.npy"),
        source_state_sha256=capture["state_sha256"], exchange_lineage=lineage, **correction,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "run", "checkpoint", "exchange", "declared_hosts", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--gap-tolerance", type=float, default=6e-8,
                        help="Absolute stopping tolerance for exhaustive host pricing.")
    parser.add_argument("--projected", type=Path, help="Use the verified PSD correction of this same exchange as the working aggregate.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        result = Path(directory) / "result"
        checkpoint = result / "checkpoint"
        pricing = result / "pricing"
        checkpoint.mkdir(parents=True)
        pricing.mkdir()
        prepare(args.model, args.run, args.checkpoint, args.exchange, checkpoint, args.projected)
        solve(args.model, checkpoint, args.declared_hosts, pricing, 16, args.gap_tolerance)
        result.rename(args.output)
