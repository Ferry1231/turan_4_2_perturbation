"""Independent seven-vertex certificate verifier. CPython standard library only, no caches.

Triples, roots and free sets use lexicographic order. A score is a single
integer over a common denominator; all averaging is by exact finite counting.
Usage: python3 -I independent_verify.py with-root.json
"""

import argparse
import hashlib
import json
import os
import sys
from array import array
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, permutations
from math import comb, factorial, gcd, lcm
from multiprocessing import get_context
from pathlib import Path
from time import monotonic_ns


def triples(n):
    return list(combinations(range(n), 3))


def projection(positions):
    """Eight input bits per lookup, with zeros outside this projection."""
    chunks = defaultdict(list)
    for new, old in enumerate(positions):
        chunks[old // 8].append((old % 8, new))
    tables = []
    for chunk, pairs in chunks.items():
        table = [sum(((v >> i) & 1) << j for i, j in pairs) for v in range(256)]
        tables.append((8 * chunk, table))
    return lambda h: sum(t[(h >> s) & 255] for s, t in tables)


def relabel(n, p):
    edges = triples(n)
    return projection([edges.index(tuple(sorted(p[i] for i in e))) for e in edges])


def gram(block):
    """Integer Gram divided by L*den. Pack signed rows as radix polynomials."""
    terms = block["terms"]
    dim = len(block["flags"])
    maxima = [max(map(abs, v)) for _, v in terms]
    L = lcm(*(m * m for m in maxima))
    bias = L * sum(w for w, _ in terms)
    width = ((2 * bias).bit_length() + 7) // 8
    base = 1 << (8 * width)
    unit = (base**dim - 1) // (base - 1)
    # All shifted digits lie in [0, 2*m] and are smaller than the radix.
    # Subtracting m from each digit recovers the signed polynomial exactly.
    weighted = []
    for (w, v), m in zip(terms, maxima):
        assert len(v) == dim and w > 0 and m
        digits = b"".join((z + m).to_bytes(width, "little") for z in v)
        encoded = int.from_bytes(digits, "little") - m * unit
        weighted.append((w * (L // (m * m)) * encoded, v))
    rows = []
    for i in range(dim):
        packed = bias * unit + sum(k * v[i] for k, v in weighted)
        data = packed.to_bytes(width * dim, "little")
        rows.append(
            [
                int.from_bytes(data[j : j + width], "little") - bias
                for j in range(0, len(data), width)
            ]
        )
    return L, rows


def root_maps(b):
    """Identify a physical labelled flag with one canonical-root orientation."""
    s, l, r = b["s"], b["l"], b["root"]
    flags = b["flags"]
    ix = {f: i for i, f in enumerate(flags)}
    aut = []
    seen = set()
    lookup = {}
    for p in permutations(range(s)):
        # relabel reads the original graph in the vertex order p.
        raw = relabel(s, p)(r)
        if raw in seen and raw != r:
            continue
        moves = [relabel(l, p + q) for q in permutations(range(s, l))]
        if raw == r:
            aut.append([ix[min(move(f) for move in moves)] for f in flags])
        if raw not in seen:
            for i, f in enumerate(flags):
                for move in moves:
                    lookup[move(f)] = i
            seen.add(raw)
    return lookup, aut


def group_blocks(cert):
    groups = defaultdict(list)
    for block in cert["blocks"]:
        groups[block["s"], block["l"], block["second"]].append(block)
    return groups


def set_gram_inputs(blocks):
    """Give each forked worker the original, read-only square lists."""
    global GRAM_INPUTS
    GRAM_INPUTS = blocks


def gram_chunk(job):
    index, first, last = job
    block = GRAM_INPUTS[index]
    local = {**block, "terms": block["terms"][first:last]}
    denominator, rows = gram(local)
    return index, denominator, rows


def build_grams(blocks, workers):
    """Sum independent term batches as rational matrices over their exact common denominator."""
    reduced = []
    factors = []
    for block in blocks:
        terms = block["terms"]
        # Remove a common integer weight before packing and restore it after orbit averaging.
        factor = gcd(*(w for w, _ in terms))
        factors.append(factor)
        if factor != 1:
            block = {**block, "terms": [(w // factor, v) for w, v in terms]}
        reduced.append(block)
    if workers == 1:
        return [(factor, *gram(block)) for factor, block in zip(factors, reduced)]
    # Each packed Gram takes roughly (number of terms) * dimension squared work.
    costs = [len(b["terms"]) * len(b["flags"]) ** 2 for b in reduced]
    budget = max(1, sum(costs) // (3 * workers))
    jobs = []
    for index, block in enumerate(reduced):
        chunk = max(64, budget // len(block["flags"]) ** 2)
        count = len(block["terms"])
        for first in range(0, count, chunk):
            jobs.append((index, first, min(first + chunk, count)))
    result = [None] * len(reduced)
    # Fork shares the input squares read-only. Workers return integer matrices.
    with get_context("fork").Pool(
        min(workers, len(jobs)), initializer=set_gram_inputs, initargs=(reduced,)
    ) as pool:
        for index, denominator, rows in pool.imap_unordered(gram_chunk, jobs):
            previous = result[index]
            if previous is None:
                result[index] = (factors[index], denominator, rows)
                continue
            factor, old_den, old = previous
            common = lcm(old_den, denominator)
            left, right = common // old_den, common // denominator
            merged = [
                [left * x + right * y for x, y in zip(a, b)]
                for a, b in zip(old, rows)
            ]
            result[index] = (factor, common, merged)
    return result


def build(cert, workers=1):
    A, V = cert["aux"]
    den = cert["den"]
    T = triples(7)
    rawgroups = group_blocks(cert)
    ordered = [b for group in rawgroups.values() for b in group]
    grams = iter(build_grams(ordered, workers))
    blocks = []
    plans = []
    for (s, l, second), bs in rawgroups.items():
        exsize = l - s
        events = comb(7, s) * comb(7 - s, exsize) * comb(7 - l, exsize) // 2
        lookup = array("i", [-1]) * (1 << comb(l, 3))
        for b in bs:
            mapping, aut = root_maps(b)
            factor, L, G = next(grams)
            dim = len(G)
            divisor = den * L * events * factorial(s) * (V if second else 1)
            blocks.append((divisor, dim, G, aut, second, factor))
            bi = len(blocks) - 1
            for f, i in mapping.items():
                lookup[f] = (bi << 12) | i
        sets = []
        for R in combinations(range(7), s):
            rest = tuple(sorted(set(range(7)) - set(R)))
            free = list(combinations(rest, exsize))
            # Each flag is projected from the seven-vertex host exactly once per root.
            projs = [
                projection(
                    [T.index(tuple(sorted((R + a)[i] for i in e))) for e in triples(l)]
                )
                for a in free
            ]
            pairs = [
                (i, j)
                for i, j in combinations(range(len(free)), 2)
                if not (set(free[i]) & set(free[j]))
            ]
            outside = (1 << T.index(rest)) if second else 0
            sets.append((projs, pairs, outside))
        plans.append((lookup, sets))
    D = lcm(630 * den, *(b[0] for b in blocks))
    tables = []
    for divisor, dim, G, aut, second, factor in blocks:
        # Average on simultaneous root-automorphism orbits, including multiplicity.
        out = [None] * (dim * dim)
        multiplier = (D // divisor) * factor
        for i in range(dim):
            for j in range(i, dim):
                if out[i * dim + j] is not None:
                    continue
                orbit = [(p[i], p[j]) for p in aut]
                z = sum(G[a][b] for a, b in orbit) * multiplier
                entry = (z * A, z * (A - V)) if second else z
                for a, b in orbit:
                    out[a * dim + b] = out[b * dim + a] = entry
        tables.append((dim, out))
    return D, plans, tables


def six_classes():
    """Generate all six-vertex orbits; record every legal orbit and stabilizer."""
    T = triples(6)
    labels = list(permutations(range(6)))
    moves = [relabel(6, p) for p in labels]
    canon = array("i", [-1]) * (1 << 20)
    legal = []
    forbidden = [
        sum(1 << T.index(e) for e in combinations(q, 3))
        for q in combinations(range(6), 4)
    ]
    for h in range(1 << 20):
        if canon[h] >= 0:
            continue
        orbit = [m(h) for m in moves]
        for v in orbit:
            canon[v] = h
        if all(h & f != f for f in forbidden):
            legal.append((h, [p for p, v in zip(labels, orbit) if v == h]))
    assert len(legal) == 964
    return canon, legal


def score(h, parts=None):
    edges = [i for i, t in enumerate(T7) if h >> i & 1]
    a = sum((h & DIS[i]).bit_count() for i in edges)
    b = sum((h & ONE[i]).bit_count() for i in edges)
    val = (18 * len(edges) * DEN + 3 * STATION * (9 * a - 2 * b)) * (
        COMMON // (630 * DEN)
    )
    second_part = 0
    for lookup, sets in PLANS:
        for projs, pairs, outside in sets:
            codes = [lookup[p(h)] for p in projs]
            if codes[0] < 0:
                continue
            block = codes[0] >> 12
            dim, tab = TABLES[block]
            idx = [c & 4095 for c in codes]
            if outside:
                z = int(bool(h & outside))
                contribution = sum(tab[idx[i] * dim + idx[j]][z] for i, j in pairs)
                if FIXED_ABLATION:
                    second_part += contribution
            else:
                contribution = sum(tab[idx[i] * dim + idx[j]] for i, j in pairs)
            val += contribution
            if parts is not None:
                parts[block] += contribution
    return val, val - second_part if FIXED_ABLATION else None


def read_distribution(path):
    data = path.read_bytes()
    rows = json.loads(data)
    if not rows or any(
        type(mask) is not int or type(weight) is not str for mask, weight in rows
    ):
        raise ValueError("Expected integer masks and quoted rational masses")
    if len({mask for mask, weight in rows}) != len(rows):
        raise ValueError("Duplicate host masks")
    weights = [Fraction(weight) for _, weight in rows]
    denominator = lcm(*(w.denominator for w in weights))
    edges = triples(7)
    forbidden = [
        sum(1 << edges.index(e) for e in combinations(q, 3))
        for q in combinations(range(7), 4)
    ]
    for mask, _ in rows:
        if not 0 <= mask < 1 << 35 or any(mask & q == q for q in forbidden):
            raise ValueError(f"Illegal seven-vertex mask {mask}")
    return rows, weights, denominator, hashlib.sha256(data).hexdigest()


def distribution_pairing(path, target, cert):
    rows, weights, divisor, digest = read_distribution(path)
    totals = [0] * len(TABLES)
    total_score = ordinary_score = edge_sum = station_sum = 0
    for (mask, _), weight in zip(rows, weights):
        units = weight.numerator * (divisor // weight.denominator)
        parts = [0] * len(totals)
        full, omitted = score(mask, parts)
        for i, value in enumerate(parts):
            totals[i] += units * value
        if full * target.denominator > target.numerator * COMMON:
            raise ArithmeticError("Certificate target fails on a witness host")
        total_score += units * full
        ordinary_score += units * omitted
        edge_sum += units * mask.bit_count()
        edges = [i for i in range(35) if mask >> i & 1]
        pairs0 = sum((mask & DIS[i]).bit_count() for i in edges)
        pairs1 = sum((mask & ONE[i]).bit_count() for i in edges)
        station_sum += units * (9 * pairs0 - 2 * pairs1)
    mass = sum(weights)
    density = Fraction(edge_sum, 35 * divisor)
    station = Fraction(STATION * station_sum, DEN * 210 * divisor)
    expected = Fraction(total_score, COMMON * divisor)
    root = Fraction(total_score - ordinary_score, COMMON * divisor)
    ordinary = Fraction(ordinary_score, COMMON * divisor) - density - station
    slack = mass * target - expected
    blocks = [b for group in group_blocks(cert).values() for b in group]
    pairings = [Fraction(v, COMMON * divisor) for v in totals]
    if len(pairings) != len(blocks) or sum(pairings) != ordinary + root or sum(
        v for v, b in zip(pairings, blocks) if b["second"]
    ) != root:
        raise ArithmeticError("Block pairings disagree with the independently accumulated totals")
    if slack + ordinary + root + station != mass * target - density:
        raise ArithmeticError("Primal-dual gap decomposition failed")
    return {
        "distribution_sha256": digest,
        "support": len(rows),
        "minimum_mass": str(min(weights)),
        "total_mass": str(mass),
        "target": str(target),
        "density": str(density),
        "mass_scaled_target_minus_density": str(mass * target - density),
        "average_host_slack": str(slack),
        "sum_absolute_block_pairings": str(sum(map(abs, pairings))),
        "block_pairings": [
            {"s": b["s"], "l": b["l"], "root": b["root"], "second": b["second"], "value": str(v)}
            for b, v in zip(blocks, pairings)
        ],
        "stationarity_contribution": str(station),
        "ordinary_square_contribution": str(ordinary),
        "perturbation_square_contribution": str(root),
    }


def extend(item):
    h, aut = item
    pairs = list(combinations(range(6), 2))
    illegal = [
        sum(1 << pairs.index(p) for p in combinations(e, 2))
        for i, e in enumerate(triples(6))
        if h >> i & 1
    ]
    ok = bytearray([1]) * 32768
    for f in illegal:
        rem = 32767 ^ f
        k = rem
        while True:
            ok[k | f] = 0
            if not k:
                break
            k = (k - 1) & rem
    total = sum(ok)
    tested = 0
    best = None
    fixed_best = None
    arg = 0
    maps = [
        projection([pairs.index(tuple(sorted(p[i] for i in e))) for e in pairs])
        for p in aut
    ]
    base = sum(1 << T7.index(e) for i, e in enumerate(triples(6)) if h >> i & 1)
    for link in range(32768):
        if not ok[link]:
            continue
        for move in maps:
            ok[move(link)] = 0
        host = base | LINK[link]
        # Every orbit has a labelling with minimum deletion card at vertex 6.
        if any(CANON[card(host)] < h for card in CARDS):
            continue
        v, fixed = score(host)
        tested += 1
        if best is None or v > best or (v == best and host < arg):
            best, arg = v, host
        if fixed is not None and (fixed_best is None or fixed > fixed_best):
            fixed_best = fixed
    return total, tested, best, arg, fixed_best


def validate(cert):
    assert type(cert["den"]) is int and cert["den"] > 0
    assert type(cert["stationarity"]) is int
    for name in ("target", "aux"):
        p, q = cert[name]
        assert type(p) is type(q) is int and 0 <= p <= q and q > 0
    seen = set()
    for b in cert["blocks"]:
        s, l, r, second = (b[k] for k in ("s", "l", "root", "second"))
        assert type(second) is bool and 0 <= s < l and 2 * l - s <= 7
        assert (s, l, second, r) not in seen and b["terms"]
        seen.add((s, l, second, r))
        assert not second or (s, l) == (4, 5)
        assert 0 <= r < 1 << comb(s, 3) and all(
            relabel(s, p)(r) >= r for p in permutations(range(s))
        )
        t = triples(l)
        rootpos = [t.index(e) for e in triples(s)]
        freepos = [i for i in range(len(t)) if i not in rootpos]
        mask = sum(((r >> i) & 1) << k for i, k in enumerate(rootpos))
        forbidden = [
            sum(1 << t.index(e) for e in combinations(q, 3))
            for q in combinations(range(l), 4)
        ]
        free_moves = [
            relabel(l, tuple(range(s)) + q) for q in permutations(range(s, l))
        ]
        flags = set()
        for raw in range(1 << len(freepos)):
            h = mask | sum(((raw >> i) & 1) << k for i, k in enumerate(freepos))
            if all(h & f != f for f in forbidden):
                flags.add(min(p(h) for p in free_moves))
        assert b["flags"] == sorted(flags) and len(flags) < 4096
        for w, v in b["terms"]:
            assert type(w) is int and w > 0 and len(v) == len(flags)
            assert all(type(a) is int for a in v) and any(v)


def jensen_check(cert):
    # For the proof's bootstrap, S=sum lambda E[I(Eg)^2] <= sum lambda E[I g^2].
    entries = defaultdict(Fraction)
    for b in cert["blocks"]:
        if b["second"]:
            assert (b["s"], b["l"]) == (4, 5)
            for w, v in b["terms"]:
                divisor = cert["den"] * max(map(abs, v)) ** 2
                for flag, x in zip(b["flags"], v):
                    entries[flag] += Fraction(w * x * x, divisor)
    ts = triples(5)
    forbidden = [
        sum(1 << ts.index(e) for e in combinations(q, 3))
        for q in combinations(range(5), 4)
    ]
    moves = [relabel(5, p) for p in permutations(range(5))]
    bound = max(
        sum((entries.get(m(h), 0) for m in moves), Fraction()) / 120
        for h in range(1024)
        if all(h & f != f for f in forbidden)
    )
    assert bound < 1 and (
        not entries or Fraction(*cert["target"]) < Fraction(*cert["aux"])
    )
    print("Jensen coefficient < 1 verified on all legal five-vertex hosts", flush=True)
    return bound


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Verification requires assertions enabled.")
    began = monotonic_ns()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    default_workers = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    parser.add_argument("--workers", type=int, default=min(32, default_workers))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--jensen-only", action="store_true")
    mode.add_argument(
        "--distribution",
        type=Path,
        help="Compute the exact gap decomposition on the supplied host distribution.",
    )
    parser.add_argument("--fixed-ablation", action="store_true")
    options = parser.parse_args()
    assert options.workers > 0
    FIXED_ABLATION = options.fixed_ablation or options.distribution is not None

    def invalid_number(_):
        sys.exit("Non-integer JSON input")

    data = options.certificate.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    cert = json.loads(
        data,
        parse_float=invalid_number,
        parse_constant=invalid_number,
    )
    del data
    print("Certificate SHA-256", digest, flush=True)
    validate(cert)
    coefficient = jensen_check(cert)
    if options.jensen_only:
        print("Maximum five-vertex Jensen coefficient", coefficient)
        sys.exit(0)
    DEN = cert["den"]
    STATION = cert["stationarity"]
    T7 = triples(7)
    assert cert["den"] > 0 and cert["blocks"]
    COMMON, PLANS, TABLES = build(cert, options.workers)
    DIS = [
        sum(1 << j for j in range(i) if len(set(t) & set(T7[j])) == 0)
        for i, t in enumerate(T7)
    ]
    ONE = [
        sum(1 << j for j in range(i) if len(set(t) & set(T7[j])) == 1)
        for i, t in enumerate(T7)
    ]
    if options.distribution is not None:
        result = distribution_pairing(options.distribution, Fraction(*cert["target"]), cert)
        result["certificate_sha256"] = digest
        print(json.dumps(result, indent=2))
        sys.exit(0)
    CANON, legal = six_classes()
    CARDS = [
        projection(
            [T7.index(e) for e in combinations([i for i in range(7) if i != v], 3)]
        )
        for v in range(6)
    ]
    pos = [T7.index(p + (6,)) for p in combinations(range(6), 2)]
    LINK = [0] * 32768
    for i in range(1, 32768):
        LINK[i] = LINK[i & (i - 1)] | (1 << pos[(i & -i).bit_length() - 1])
    print(
        "Built exact rational tables. Common denominator bits:",
        COMMON.bit_length(),
        flush=True,
    )
    total = tested = done = 0
    best = None
    arg = 0
    fixed_best = None
    with get_context("fork").Pool(options.workers) as pool:
        for n, k, v, h, fixed in pool.imap_unordered(extend, reversed(legal)):
            total += n
            tested += k
            done += 1
            if k and (best is None or v > best or (v == best and h < arg)):
                best, arg = v, h
            if fixed is not None and (fixed_best is None or fixed > fixed_best):
                fixed_best = fixed
            if done % 100 == 0:
                print("six-vertex orbits completed", done, "/", len(legal), flush=True)
    value = Fraction(best, COMMON)
    target = Fraction(*cert["target"])
    assert total == 13051375 and tested == 1313370
    if value > target:
        raise ArithmeticError(f"Target exceeded on host {arg} by {value - target}")
    print("raw extensions", total, "exact rows scored", tested, "maximizer mask", arg)
    print("exact maximum", value, "verified upper bound", target)
    if FIXED_ABLATION:
        print("maximum after removing perturbation terms", Fraction(fixed_best, COMMON))
        print(
            "difference with all other multipliers fixed",
            Fraction(fixed_best - best, COMMON),
        )
    print("elapsed milliseconds", (monotonic_ns() - began) // 1000000)
    print("PASS", flush=True)
