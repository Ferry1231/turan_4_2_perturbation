"""Generate the native sparse SDP from lexicographic triples and ordered roots."""

import argparse
import ctypes
import json
import os
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T7 = list(combinations(range(7), 3))
FAMILIES = [(0, 3), (1, 3), (2, 4), (3, 4), (4, 5), (1, 4), (3, 5), (5, 6)]


def bits(n):
    return list(combinations(range(n), 3))


def moves(values, n, p):
    """Read a flag in vertex order p."""
    result = np.zeros_like(values)
    triples = bits(n)
    for j, t in enumerate(triples):
        k = triples.index(tuple(sorted(p[i] for i in t)))
        result |= ((values >> k) & 1) << j
    return result


def expand(mask, positions):
    return sum(((mask >> i) & 1) << k for i, k in enumerate(positions))


def blocks(s, l):
    roots = bits(s)
    triples = bits(l)
    rootpos = [triples.index(t) for t in roots]
    extpos = [i for i in range(len(triples)) if i not in rootpos]
    forbidden = [
        sum(1 << triples.index(t) for t in combinations(q, 3))
        for q in combinations(range(l), 4)
    ]
    ext = np.array([expand(i, extpos) for i in range(1 << len(extpos))])
    outside_orders = list(permutations(range(s, l)))
    lookup = np.full(1 << len(triples), -1, dtype=np.int32)
    specs = []
    seen = set()
    for root in range(1 << len(roots)):
        if root in seen:
            continue
        reps = {}
        stabilizer = []
        for p in permutations(range(s)):
            r = int(moves(np.array(root), s, p))
            reps.setdefault(r, p)
            if r == root:
                stabilizer.append(p)
        seen.update(reps)
        raw = ext | expand(root, rootpos)
        for f in forbidden:
            raw = raw[(raw & f) != f]
        if not len(raw):
            continue

        def canonical(values, p):
            return np.minimum.reduce([moves(values, l, p + q) for q in outside_orders])

        flags = np.unique(canonical(raw, tuple(range(s))))
        ids = np.arange(len(flags), dtype=np.int32)
        for p in reps.values():
            for q in outside_orders:
                lookup[moves(flags, l, p + q)] = (len(specs) << 12) | ids
        aut = [np.searchsorted(flags, canonical(flags, p)).tolist() for p in stabilizer]
        assert all(sorted(perm) == ids.tolist() for perm in aut)
        specs.append(dict(s=s, l=l, root=root, flags=flags.tolist(), aut=aut))
    return specs, lookup


def events(s, l):
    patterns = []
    pairs = []
    outside = []
    for r in combinations(range(7), s):
        rest = sorted(set(range(7)) - set(r))
        free = list(combinations(rest, l - s))
        start = len(patterns)
        for group in free:
            order = r + group
            patterns.append(
                [T7.index(tuple(sorted(order[i] for i in t))) for t in bits(l)]
            )
        for i, j in combinations(range(len(free)), 2):
            if set(free[i]).isdisjoint(free[j]):
                pairs.append((start + i, start + j))
                outside.append(1 << T7.index(tuple(rest)) if (s, l) == (4, 5) else 0)
    return patterns, pairs, outside


def library():
    lib = ctypes.CDLL(str(Path(os.environ.get("TURAN_BUILD_DIR", HERE)) / "native.so"))
    a = np.ctypeslib.ndpointer
    i = ctypes.c_int
    ints = a(dtype=np.int32, flags="C_CONTIGUOUS")
    masks = a(dtype=np.uint64, flags="C_CONTIGUOUS")
    doubles = a(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.encode.argtypes = [i, masks, i, i, ints, ints, ints, ints, i, ints, masks, ints]
    lib.evaluate.argtypes = [i, i, ints, doubles, ctypes.c_double, i, doubles]
    lib.evaluate.restype = None
    lib.separate_native.argtypes = [i, doubles, i, doubles, doubles]
    lib.master_native.argtypes = [
        i,
        i,
        a(dtype=np.int64, flags="C_CONTIGUOUS"),
        ints,
        doubles,
        doubles,
        doubles,
        doubles,
        i,
        ints,
        ints,
    ]
    lib.master_native.restype = ctypes.c_char_p
    return lib


def generate(cache):
    cache.mkdir(parents=True, exist_ok=True)
    hosts = np.fromfile(cache / "catalog.bin", dtype="<u8")
    assert len(hosts) == 1295600 and hosts[0] == 0 and np.all(hosts[1:] > hosts[:-1])
    np.save(cache / "hosts.npy", hosts)
    lib = library()
    metadata = []
    for s, l in FAMILIES:
        specs, lookup = blocks(s, l)
        patterns, pairs, outside = events(s, l)
        dim = np.array([len(b["flags"]) for b in specs], np.int32)
        offset = np.array([0, *np.cumsum(dim * dim)[:-1]], np.int32)
        name = f"events-{s}-{l}.npy"
        output = np.lib.format.open_memmap(
            cache / (name + ".tmp"), "w+", np.int32, (len(hosts), len(pairs))
        )
        ret = lib.encode(
            len(hosts),
            hosts,
            len(patterns),
            len(bits(l)),
            np.int32(patterns),
            lookup,
            offset,
            dim,
            len(pairs),
            np.int32(pairs),
            np.uint64(outside),
            output,
        )
        if ret:
            raise ValueError("Illegal flag or inconsistent root in catalog")
        output.flush()
        del output
        (cache / (name + ".tmp")).replace(cache / name)
        for b, o in zip(specs, offset):
            b["offset"] = int(o)
        metadata.append(dict(name=name, s=s, l=l, events=len(pairs), blocks=specs))
        print(name, len(specs), len(pairs), flush=True)
    (cache / "model.tmp").write_text(json.dumps(metadata))
    (cache / "model.tmp").replace(cache / "model.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    generate(parser.parse_args().cache)
