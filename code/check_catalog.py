"""Independently check the orbit and outside-edge entry of every catalog event."""

import argparse
import ctypes
import json
import math
import os
from itertools import combinations, permutations
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from independent_verify import relabel, root_maps, six_classes


def flag_indices(group, cache):
    s, size = group["s"], group["l"]
    triples = list(combinations(range(size), 3))
    lookup = np.full(1 << len(triples), -1, dtype=np.int32)
    raw = np.arange(len(lookup), dtype=np.int32)
    legal = np.ones(len(raw), dtype=bool)
    for four in combinations(range(size), 4):
        mask = sum(1 << triples.index(t) for t in combinations(four, 3))
        legal &= (raw & mask) != mask
    offsets, dimensions, orbits = [], [], []
    offset = 0
    orbit_offset = 0
    free_orders = [
        relabel(size, tuple(range(s)) + p) for p in permutations(range(s, size))
    ]
    root_positions = [triples.index(t) for t in combinations(range(s), 3)]
    for block_index, block in enumerate(group["blocks"]):
        assert block["start"] == orbit_offset
        orbit_offset += block["count"]
        flags = block["flags"]
        assert flags == sorted(set(flags)) and all(legal[f] for f in flags)
        assert all(min(move(f) for move in free_orders) == f for f in flags)
        assert all(
            sum(((f >> pos) & 1) << j for j, pos in enumerate(root_positions))
            == block["root"]
            for f in flags
        )
        mapping, automorphisms = root_maps(block)
        assert sorted(map(tuple, automorphisms)) == sorted(map(tuple, block["aut"]))
        for f, index in mapping.items():
            assert lookup[f] == -1
            lookup[f] = (block_index << 12) | index
        dim = len(flags)
        with np.load(cache / block["orbit"]) as orbit:
            inverse, reps, sizes = (orbit[k] for k in ("inverse", "reps", "sizes"))
            assert inverse.shape == (dim, dim) and len(reps) == block["count"]
            left, right = np.divmod(reps, dim)
            reached = np.full((dim, dim), -1, dtype=np.int32)
            labels = np.arange(len(reps), dtype=np.int32)
            for automorphism in automorphisms:
                perm = np.asarray(automorphism)
                a, b = perm[left], perm[right]
                assert np.array_equal(inverse[a, b], labels) and np.array_equal(
                    inverse[b, a], labels
                )
                reached[a, b], reached[b, a] = labels, labels
            assert np.array_equal(reached, inverse)
            assert np.array_equal(np.bincount(reached.ravel()), sizes)
        offsets.append(offset)
        dimensions.append(dim)
        offset += dim * dim
        orbits.append(block["start"] + reached.ravel())
    assert orbit_offset == group["size"]
    assert np.array_equal(lookup >= 0, legal)
    return lookup, np.int32(offsets), np.int32(dimensions), np.concatenate(orbits)


def event_plan(s, size):
    host_triples = list(combinations(range(7), 3))
    flag_triples = list(combinations(range(size), 3))
    positions, pairs, outside = [], [], []
    for root in combinations(range(7), s):
        rest = sorted(set(range(7)) - set(root))
        indices = {}
        for group in combinations(rest, size - s):
            # Reverse both label orders and exchange the two flags below.
            ordered = tuple(reversed(root)) + tuple(reversed(group))
            indices[group] = len(positions)
            positions.append(
                [
                    host_triples.index(tuple(sorted(ordered[i] for i in t)))
                    for t in flag_triples
                ]
            )
        for left in indices:
            for right in combinations(sorted(set(rest) - set(left)), size - s):
                if left < right:
                    pairs.append((indices[right], indices[left]))
                    outside.append(
                        1 << host_triples.index(tuple(rest))
                        if (s, size) == (4, 5)
                        else 0
                    )
    return np.int32(positions), np.int32(pairs), np.uint64(outside)


def check_orbit_count(lib, hosts):
    # Count all labelled graphs by a distinguished seventh vertex. Its link
    # may contain a triangle only on triples absent from the old six vertices.
    _, six = six_classes()
    pairs = list(combinations(range(6), 2))
    link = np.arange(1 << 15, dtype=np.int32)
    triangles = np.zeros_like(link)
    for i, edge in enumerate(combinations(range(6), 3)):
        mask = sum(1 << pairs.index(pair) for pair in combinations(edge, 2))
        triangles |= ((link & mask) == mask).astype(np.int32) << i
    labelled = 0
    raw = 0
    for h, automorphisms in six:
        links = int(np.count_nonzero((triangles & h) == 0))
        raw += links
        assert 720 % len(automorphisms) == 0
        labelled += (720 // len(automorphisms)) * links
    keys = np.empty_like(hosts)
    orders = np.empty(len(hosts), dtype=np.int32)
    masks = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
    ix = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f = lib.check_classes
    f.argtypes = [ctypes.c_int, masks, masks, ix]
    f.restype = ctypes.c_int64
    assert f(len(hosts), hosts, keys, orders) == 0
    assert np.all(orders > 0) and np.all(5040 % orders == 0)
    assert len(np.unique(keys)) == len(hosts)
    represented = int(np.sum(5040 // orders, dtype=np.int64))
    assert represented == labelled and raw == 13051375
    print(
        f"PASS {labelled} labelled seven-vertex graphs in {len(hosts)} distinct orbits",
        flush=True,
    )


def run(cache):
    started = time.monotonic()
    binary = (
        Path(os.environ.get("TURAN_BUILD_DIR", Path(__file__).parent))
        / "check_catalog.so"
    )
    lib = ctypes.CDLL(str(binary.resolve()))
    check = lib.check_events
    integer = ctypes.c_int
    ix = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    masks = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
    check.argtypes = [
        integer,
        masks,
        integer,
        integer,
        ix,
        ix,
        ix,
        ix,
        ix,
        integer,
        ix,
        masks,
        ix,
    ]
    check.restype = ctypes.c_int64
    hosts = np.load(cache / "hosts.npy", mmap_mode="r")
    assert len(hosts) == 1295600
    check_orbit_count(lib, hosts)
    groups = json.loads((cache / "orbits.json").read_bytes())
    expected = {(0, 3), (1, 3), (2, 4), (3, 4), (4, 5), (1, 4), (3, 5), (5, 6)}
    assert (
        len(groups) == len(expected) and {(g["s"], g["l"]) for g in groups} == expected
    )
    total = 0
    for g in groups:
        s, size = g["s"], g["l"]
        lookup, offsets, dimensions, orbits = flag_indices(g, cache)
        positions, pairs, outside = event_plan(s, size)
        codes = np.load(cache / g["file"], mmap_mode="r")
        events = (
            math.comb(7, s)
            * math.comb(7 - s, size - s)
            * math.comb(7 - size, size - s)
            // 2
        )
        assert (
            codes.shape == (len(hosts), events) and len(pairs) == events == g["events"]
        )
        errors = check(
            len(hosts),
            hosts,
            len(positions),
            positions.shape[1],
            positions,
            lookup,
            offsets,
            dimensions,
            orbits,
            events,
            pairs,
            outside,
            codes,
        )
        if errors:
            raise ArithmeticError(
                f"Family {(s, size)} has {errors} incorrect event entries"
            )
        total += codes.size
        print(f"PASS family {s} {size}: {codes.size} event entries", flush=True)
    print(
        f"PASS {len(hosts)} hosts, {total} event entries, {time.monotonic() - started:.3f} seconds",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    run(p.parse_args().cache)
