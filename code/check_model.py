"""Compare native entries with all 7! labellings using integer cross products."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
import json
import math
from pathlib import Path

import numpy as np


def extract(mask, positions):
    return sum(((mask >> p) & 1) << i for i, p in enumerate(positions))


def check(cache):
    hosts = np.load(cache / "hosts.npy")
    groups = json.loads((cache / "orbits.json").read_text())
    # Deterministic witnesses for every root, augmented by uniform catalog samples.
    rng = np.random.default_rng(4217)
    rows = set(map(int, rng.choice(len(hosts), 12, replace=False)))
    for g in groups:
        codes = np.load(cache / g["file"], mmap_mode="r")[:, 0]
        clean = np.where(codes < 0, ~codes, codes)
        for b in g["blocks"]:
            rows.add(
                int(
                    np.flatnonzero(
                        (clean >= b["start"]) & (clean < b["start"] + b["count"])
                    )[0]
                )
            )
    labels = list(permutations(range(7)))
    t7 = list(combinations(range(7), 3))
    shuffle = [[t7.index(tuple(sorted(p[i] for i in t))) for t in t7] for p in labels]
    # Assemble all labelled host masks once. Keep exact integer multiplicities.
    labelled = {
        row: Counter(extract(int(hosts[row]), m) for m in shuffle)
        for row in sorted(rows)
    }
    for g in groups:
        codes = np.load(cache / g["file"], mmap_mode="r")
        s, l = g["s"], g["l"]
        t = list(combinations(range(l), 3))
        root_at = [t7.index(e) for e in combinations(range(s), 3)]
        first = [t7.index(e) for e in t]
        order = tuple(range(s)) + tuple(range(l, 2 * l - s))
        other = [t7.index(tuple(order[i] for i in e)) for e in t]
        outside = t7.index((4, 5, 6)) if (s, l) == (4, 5) else None
        free_maps = [
            [t.index(tuple(sorted(p[i] for i in e))) for e in t]
            for q in permutations(range(s, l))
            for p in [tuple(range(s)) + q]
        ]
        roottypes = {}
        for b in g["blocks"]:
            data = np.load(cache / b["orbit"])
            lookup = {}
            for i, f in enumerate(b["flags"]):
                for perm in free_maps:
                    lookup[extract(f, perm)] = i
            roottypes[b["root"]] = (b, lookup, data["inverse"], data["sizes"])
        covered = set()
        for row, lab in labelled.items():
            counts = Counter()
            for h, n in lab.items():
                r = extract(h, root_at)
                if r not in roottypes:
                    continue
                b, lookup, inv, sizes = roottypes[r]
                i = lookup[extract(h, first)]
                j = lookup[extract(h, other)]
                z = (h >> outside) & 1 if outside is not None else 0
                counts[r, i, j, z] += n
                covered.add((r, z))
            events = Counter(map(int, codes[row]))
            # Check each individual matrix entry and exhaust all event mass.
            total = 0
            for (r, i, j, z), n in counts.items():
                b, lookup, inv, sizes = roottypes[r]
                orb = int(inv[i, j])
                idx = b["start"] + orb
                mult = events[~idx if z else idx]
                assert n * math.factorial(s) * g["events"] * int(
                    sizes[orb]
                ) == 5040 * mult * len(b["aut"])
                total += Fraction(n * math.factorial(s), len(b["aut"]))
            assert total == 5040
        assert {r for r, z in covered} == set(roottypes)
        if outside is not None:
            assert all((r, z) in covered for r in roottypes for z in (0, 1))
        print(
            "PASS family",
            s,
            l,
            "hosts",
            len(rows),
            "ordered labellings per host",
            len(labels),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    check(p.parse_args().cache)
