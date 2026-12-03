"""Compare every integer host score via orbit sums and via the independent verifier."""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from math import factorial, lcm
from multiprocessing import get_context
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import independent_verify as iv

# Each host uses at most 1,211 table entries. Summing digits before carrying
# stays inside signed int64. The last digit carries the sign.
BITS = 48
BASE = 1 << BITS


def assemble(group, c, blocks, cache, denominator):
    tables = np.full((2, group["size"]), 0, dtype=object)
    for spec in group["blocks"]:
        key = (group["s"], group["l"], spec["root"])
        for second in (False, True):
            b = blocks.get((*key, second))
            if b is None:
                continue
            assert b["flags"] == spec["flags"]
            scale, gram = iv.gram(b)
            with np.load(cache / spec["orbit"], allow_pickle=False) as data:
                inv, sizes = data["inverse"], data["sizes"]
            assert np.array_equal(np.bincount(inv.ravel()), sizes)
            sums = np.full(len(sizes), 0, dtype=object)
            np.add.at(sums, inv.ravel(), np.asarray(gram, dtype=object).ravel())
            den = (
                c["den"]
                * scale
                * factorial(group["s"])
                * group["events"]
                * (16 if second else 1)
            )
            assert denominator % den == 0
            factor = denominator // den
            unique = {int(d): factor // int(d) for d in np.unique(sizes)}
            assert all(v * d == factor for d, v in unique.items())
            coeff = (
                sums
                * np.array([unique[int(x)] for x in sizes], dtype=object)
                * len(spec["aut"])
            )
            sl = slice(spec["start"], spec["start"] + spec["count"])
            tables[0, sl] += coeff * (9 if second else 1)
            tables[1, sl] += coeff * (-7 if second else 1)
    return tables


def compare_rows(limits):
    start, end = limits
    best = None
    for i in range(start, end):
        h = int(HOSTS[i])
        full, _ = iv.score(h)
        independent = int(DIGITS[i, -1])
        for val in DIGITS[i, -2::-1]:
            independent = (independent << BITS) + int(val)
        independent += int(EDGE[i]) * (COMMON // 35) + int(ST[i]) * GAMMA * (
            COMMON // (210 * iv.DEN)
        )
        if independent * iv.COMMON != full * COMMON:
            raise ArithmeticError(f"Host score mismatch on {h}")
        if best is None or (independent, -h) > best:
            best = independent, -h
    return end - start, best


def run(cache, folder, workers):
    global HOSTS, DIGITS, EDGE, ST, GAMMA, COMMON
    raw = (folder / "certificate.json").read_bytes()
    digest = sha256(raw).hexdigest()
    c = json.loads(raw)
    del raw
    iv.validate(c)
    assert c["aux"] == [9, 16]
    iv.FIXED_ABLATION = False
    iv.DEN = c["den"]
    iv.STATION = GAMMA = c["stationarity"]
    iv.T7 = list(combinations(range(7), 3))
    iv.DIS, iv.ONE = (
        [
            sum(1 << j for j in range(i) if len(set(t) & set(iv.T7[j])) == k)
            for i, t in enumerate(iv.T7)
        ]
        for k in (0, 1)
    )
    iv.COMMON, iv.PLANS, iv.TABLES = iv.build(c, workers)
    HOSTS = np.load(cache / "hosts.npy", allow_pickle=False)
    with (HERE.parent / "working-hosts.txt").open() as s:
        assert np.array_equal(
            HOSTS, np.fromiter((int(line) for line in s), dtype=np.uint64)
        )
    assert len(HOSTS) == 1295600
    groups = json.loads((cache / "orbits.json").read_bytes())
    blocks = {tuple(b[k] for k in ("s", "l", "root", "second")): b for b in c["blocks"]}
    COMMON = 210 * c["den"]
    covered = set()
    for g in groups:
        for spec in g["blocks"]:
            with np.load(cache / spec["orbit"], allow_pickle=False) as data:
                sizes_lcm = lcm(*map(int, np.unique(data["sizes"])))
            for second in (False, True):
                key = (g["s"], g["l"], spec["root"], second)
                b = blocks.get(key)
                if b is None:
                    continue
                covered.add(key)
                norms = lcm(*(max(map(abs, v)) ** 2 for _, v in b["terms"]))
                COMMON = lcm(
                    COMMON,
                    c["den"]
                    * norms
                    * sizes_lcm
                    * factorial(g["s"])
                    * g["events"]
                    * (16 if second else 1),
                )
    assert covered == set(blocks)
    # Every normalized flag coordinate and multiplier A-edge has magnitude at most one.
    coefficient_bound = COMMON * (
        1 + sum(w for b in c["blocks"] for w, v in b["terms"]) // c["den"] + 1
    )
    n = (coefficient_bound.bit_length() + BITS - 1) // BITS + 1
    DIGITS = np.zeros((len(HOSTS), n), dtype=np.int64)
    assert sum(g["events"] for g in groups) * BASE < 2**63
    for g in groups:
        exact = assemble(g, c, blocks, cache, COMMON)
        assert max(map(abs, exact.flat)) <= coefficient_bound
        events = np.load(cache / g["file"], allow_pickle=False, mmap_mode="r")
        assert events.shape == (len(HOSTS), g["events"])
        for k in range(n):
            if k == n - 1:
                assert max(map(abs, exact.flat)) < BASE
                table = np.asarray(exact, dtype=np.int64)
            else:
                low = exact % BASE
                table = np.asarray(low, dtype=np.int64)
                exact = (exact - low) // BASE
            table = table.ravel()
            for i in range(0, len(HOSTS), 2048):
                codes = events[i : i + 2048]
                ids = np.where(codes < 0, g["size"] + (~codes), codes)
                assert ids.min() >= 0 and ids.max() < len(table)
                DIGITS[i : i + len(codes), k] += table[ids].sum(axis=1, dtype=np.int64)
    EDGE = np.bitwise_count(HOSTS).astype(np.int32)
    choose2 = lambda x: x * (x - 1) // 2

    def counts(vertices):
        wanted = set(vertices)
        mask = sum(1 << i for i, t in enumerate(iv.T7) if wanted <= set(t))
        return np.bitwise_count(HOSTS & mask).astype(np.int32)

    pairs2 = sum(choose2(counts(p)) for p in combinations(range(7), 2))
    pairs1 = sum(choose2(counts((v,))) for v in range(7)) - 2 * pairs2
    pairs0 = choose2(EDGE) - pairs1 - pairs2
    ST = 9 * pairs0 - 2 * pairs1
    with get_context("fork").Pool(workers) as pool:
        batches = pool.map(
            compare_rows,
            [(i, min(i + 2000, len(HOSTS))) for i in range(0, len(HOSTS), 2000)],
            chunksize=1,
        )
    count = sum(x for x, _ in batches)
    maximum, negative_mask = max(v for _, v in batches)
    maximum = F(maximum, COMMON)
    assert count == len(HOSTS)
    log = (folder / "verification.log").read_text()
    assert (
        f"exact maximum {maximum} verified upper bound" in log
        and "Certificate SHA-256 " + digest in log
    )
    return dict(
        certificate_sha256=digest,
        unique_hosts=count,
        integer_score_mismatches=0,
        orbit_denominator_bits=COMMON.bit_length(),
        direct_denominator_bits=iv.COMMON.bit_length(),
        matching_maximum=str(maximum),
        solver_catalogue_maximizer=-negative_mask,
    )


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled")
    p = ArgumentParser(description=__doc__)
    for k in ("cache", "folder", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.cache, a.folder, a.workers), indent=2) + "\n")
