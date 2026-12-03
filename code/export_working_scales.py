"""Choose a declared host witnessing the scale of each retained working column."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_working_master import sha
from search import Directions, Seven, atomic


def export(cache, checkpoint, hosts, output):
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    if sha(checkpoint / "state.json") != capture["state_sha256"]:
        raise ValueError("Working state hash mismatch")
    state = json.loads((checkpoint / "state.json").read_bytes())
    model = Seven(cache, state["origin"]["perturb"], stationarity=state["origin"].get("stationarity", True))
    directions = Directions(model, state.pop("directions"))
    masks = np.array(json.loads(hosts.read_bytes()), dtype=np.uint64)
    ids = np.searchsorted(model.hosts, masks)
    if not len(ids) or np.any(ids >= len(model.hosts)) or not np.array_equal(model.hosts[ids], masks):
        raise ValueError("Declared hosts must belong to this catalogue")
    slot = capture["slot"]
    scores = np.load(checkpoint / f".scores-{slot}.npy") - model.edge
    largest = np.full(len(directions.dirs), -1.0)
    chosen = np.zeros(len(largest), np.uint64)
    for start in range(0, len(ids), 512):
        batch = ids[start:start + 512]
        values = np.abs(directions.columns(model.operators(batch)))
        loc = np.argmax(values, axis=0)
        found = values[loc, np.arange(len(loc))]
        take = found > largest
        chosen[take] = model.hosts[batch[loc[take]]]
        largest[take] = found[take]
    aggregate_host = int(masks[np.argmax(abs(scores[ids]))])
    atomic(output, dict(state_sha256=capture["state_sha256"], declared_sha256=sha(hosts),
                         square_hosts=chosen.tolist(), incumbent_host=aggregate_host))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "checkpoint", "hosts", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.cache, args.checkpoint, args.hosts, args.output)
