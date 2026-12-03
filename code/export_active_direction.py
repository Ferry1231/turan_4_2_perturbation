"""Export a violated single-square inequality from a committed working master."""

import argparse
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np
from search import Directions, Seven


def export(model_dir, state_path, distribution, output):
    raw = state_path.read_bytes()
    state = json.loads(raw)
    model = Seven(model_dir, state["origin"]["perturb"], stationarity=state["origin"].get("stationarity", True))
    directions = Directions(model, state["directions"])
    hosts = np.asarray(state["ids"], dtype=np.int32)
    cap = state["trace_limit"]
    if type(cap) not in (int, float) or cap <= 0 or int(cap) != cap:
        raise ValueError("Expected an integral trace cap")
    columns = directions.columns(model.operators(hosts))
    norms = np.maximum(
        np.max(abs(columns), axis=0), np.asarray(directions.traces) / cap
    )
    norms[norms == 0] = 1
    del columns
    rows = json.loads(distribution.read_bytes())
    masks = np.asarray([h for h, _ in rows], dtype=np.uint64)
    ids = np.searchsorted(model.hosts, masks)
    if np.any(ids == len(model.hosts)) or not np.array_equal(model.hosts[ids], masks):
        raise ValueError("A distribution host is absent from the catalog")
    masses = [float(Fraction(w)) for _, w in rows]
    values = directions.columns(model.operators(ids)).T @ masses
    individual = np.array(
        [i for i, (_, v) in enumerate(directions.dirs) if isinstance(v, list)]
    )
    if not len(individual):
        raise ValueError("No single-square column in this working master")
    raw_min = int(individual[np.argmin(values[individual])])
    relative_min = int(individual[np.argmin((values / norms)[individual])])
    # Prefer a violation visible in unscaled units when available.
    i = raw_min if values[raw_min] < -1.1e-7 else relative_min
    key, vector = directions.dirs[i]
    output.mkdir(parents=True, exist_ok=True)
    ray = {
        "s": key[0],
        "l": key[1],
        "root": key[2],
        "second": key[3],
        "flags": model.blocks[key]["flags"],
        "vector": vector,
        "aux": state["origin"]["aux"],
    }
    master = {
        "checkpoint": state["iteration"],
        "state_sha256": sha256(raw).hexdigest(),
        "direction_index": i,
        "trace_limit": int(cap),
        "active_host_masks": model.hosts[hosts].tolist(),
    }
    for name, data in (("ray.json", ray), ("master.json", master)):
        (output / name).write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("distribution", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    export(options.model, options.state, options.distribution, options.output)
