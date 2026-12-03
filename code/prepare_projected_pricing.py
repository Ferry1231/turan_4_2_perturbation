"""Recover the captured state and pricing host set from one arm's own cold run."""

import argparse
import errno
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_working_master import sha


def prepare(model, run, checkpoint, exchange, projected, output, iteration):
    origin = json.loads((run / "origin.json").read_bytes())
    state = json.loads((checkpoint / "state.json").read_bytes())
    if (
        state["iteration"] != iteration
        or state["origin"] != origin
        or origin["initial_host_masks"] != [0]
        or origin["initial_directions"] != 0
        or origin != json.loads((checkpoint / "origin.json").read_bytes())
    ):
        raise ValueError(
            "Expected this arm's completed cold checkpoint at the requested round"
        )
    pointer = state["incumbent_checkpoint"]
    slot = pointer["slot"]
    incumbent = checkpoint / f".incumbent-{slot}.json"
    catalogue = np.load(model / "hosts.npy", mmap_mode="r")
    scores = np.load(checkpoint / f".scores-{slot}.npy", mmap_mode="r")
    capture = {
        "round": iteration,
        "slot": slot,
        "maximum": pointer["maximum"],
        "state_sha256": sha(checkpoint / "state.json"),
        "incumbent_sha256": sha(incumbent),
    }
    if (
        capture["incumbent_sha256"] != sha(run / f"incumbent-{iteration}.json")
        or scores.shape != catalogue.shape
        or scores.max() != pointer["maximum"]
    ):
        raise ValueError("The committed aggregate, scores and cold incumbent disagree")
    if (checkpoint / "capture.json").is_file() and json.loads(
        (checkpoint / "capture.json").read_bytes()
    ) != capture:
        raise ValueError("Existing capture differs from the working model")
    ids = state["ids"]
    if not ids or any(type(i) is not int or not 0 <= i < len(catalogue) for i in ids):
        raise ValueError("Invalid working host indices")
    masks = set(map(int, catalogue[ids]))
    # The primary journal retains every fourth witness and the milestone itself.
    rounds = [r for r in range(max(1, iteration - 48), iteration + 1)
              if r % 4 == 0 or r == iteration]
    files = [run / "witnesses" / f"round-{r}.json" for r in rounds]
    exchange_law = exchange / "witness/distribution.json"
    if not exchange_law.is_file():
        exchange_law = exchange / "distribution.json"
    files.append(exchange_law)
    if projected is not None:
        files.append(projected / "distribution.json")
    for path in files:
        masks.update(mask for mask, _ in json.loads(path.read_bytes()))
    masks = sorted(masks)
    idx = np.searchsorted(catalogue, np.array(masks, dtype=np.uint64))
    if idx[-1] >= len(catalogue) or not np.array_equal(catalogue[idx], masks):
        raise ValueError(
            "A pricing witness contains a host outside the generated catalogue"
        )
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        for path in [
            checkpoint / "state.json",
            checkpoint / "origin.json",
            incumbent,
            checkpoint / f".scores-{slot}.npy",
        ]:
            try:
                os.link(path, stage / path.name)
            except OSError as e:
                if e.errno != errno.EXDEV:
                    raise
                shutil.copyfile(path, stage / path.name)
        if (
            sha(stage / "state.json") != capture["state_sha256"]
            or sha(stage / incumbent.name) != capture["incumbent_sha256"]
        ):
            raise ValueError("The source changed during capture")
        (stage / "capture.json").write_text(json.dumps(capture, indent=2) + "\n")
        (stage / "initial-hosts.json").write_text(
            json.dumps(masks, separators=(",", ":"))
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "run", "checkpoint", "exchange"):
        parser.add_argument(name, type=Path)
    parser.add_argument("projected", type=Path, nargs="?", help="Include a projected correction's host distribution when available.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--round", type=int, default=900)
    a = parser.parse_args()
    prepare(a.model, a.run, a.checkpoint, a.exchange, a.projected, a.output, a.round)
