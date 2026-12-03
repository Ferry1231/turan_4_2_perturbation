"""Compress symmetric Gram entries under automorphisms of the labelled root."""

import argparse
import json
from pathlib import Path

import numpy as np


def prepare(cache):
    families = json.loads((cache / "model.json").read_text())
    for group in families:
        offset = 0
        maps = []
        for b in group["blocks"]:
            dim = len(b["flags"])
            idx = np.arange(dim, dtype=np.int32)
            symmetric = idx[:, None] * dim + idx
            symmetric = np.minimum(symmetric, symmetric.T)
            canonical = symmetric.copy()
            for perm in b["aut"]:
                np.minimum(canonical, symmetric[np.ix_(perm, perm)], out=canonical)
            reps, inv, sizes = np.unique(
                canonical, return_inverse=True, return_counts=True
            )
            inv = inv.reshape(dim, dim).astype(np.int32)
            name = f"orbit-{group['s']}-{group['l']}-{b['root']}.npz"
            np.savez(cache / name, reps=reps, inverse=inv, sizes=sizes)
            b.update(orbit=name, start=offset, count=len(reps))
            maps.append(offset + inv.ravel())
            offset += len(reps)
        original = np.load(cache / group["name"], mmap_mode="r")
        name = "orbit-" + group["name"]
        codes = np.lib.format.open_memmap(
            cache / (name + ".tmp"), "w+", np.int32, original.shape
        )
        remap = np.concatenate(maps)
        for lo in range(0, len(codes), 16384):
            raw = original[lo : lo + 16384]
            z = raw < 0
            code = remap[np.where(z, ~raw, raw)]
            codes[lo : lo + 16384] = np.where(z, ~code, code)
        codes.flush()
        del codes
        (cache / (name + ".tmp")).replace(cache / name)
        group.update(file=name, size=offset)
        print(name, offset, flush=True)
    (cache / "orbits.tmp").write_text(json.dumps(families))
    (cache / "orbits.tmp").replace(cache / "orbits.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    prepare(parser.parse_args().cache)
