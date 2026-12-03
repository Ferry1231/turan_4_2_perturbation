"""Generate, orbit-compress, and cross-check the seven-vertex native SDP model."""

import argparse
from collections import Counter
import ctypes
from fractions import Fraction
from itertools import combinations, permutations
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from verify import relabel, root_maps, six_classes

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


# --- Orbit compression (from orbits.py) ---

def prepare_orbits(cache):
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


# --- Entrywise 7! labelling check (from check_model.py) ---

def extract(mask, positions):
    return sum(((mask >> p) & 1) << i for i, p in enumerate(positions))


def check_model(cache):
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


# --- Full-catalog event check (from check_catalog.py) ---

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


def check_catalog(cache):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("build", "orbits", "check-model", "check-catalog", "all"),
        nargs="?",
        default="all",
        help="Pipeline stage to run (default: all).",
    )
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    if args.action in ("build", "all"):
        generate(args.cache)
    if args.action in ("orbits", "all"):
        prepare_orbits(args.cache)
    if args.action in ("check-model", "all"):
        check_model(args.cache)
    if args.action in ("check-catalog", "all"):
        check_catalog(args.cache)
