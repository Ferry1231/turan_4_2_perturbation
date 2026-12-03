"""Optimize a common square scale or a degree multiplier for fixed ordinary Gram matrices."""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import independent_verify as v


def price(rows):
    best = {}
    original = None
    for h in rows:
        score, _ = v.score(h)
        a = sum((h & m).bit_count() for i, m in enumerate(v.DIS) if h >> i & 1)
        b = sum((h & m).bit_count() for i, m in enumerate(v.ONE) if h >> i & 1)
        degree = 9 * a - 2 * b
        key = degree if OPTIMIZE_DEGREE else h.bit_count()
        if key not in best or (score, -h) > best[key]:
            best[key] = score, -h
        old = score + degree * GAMMA * (v.COMMON // (210 * v.DEN))
        if original is None or (old, -h) > original:
            original = old, -h
    return best, original


def optimize_degree(best, common):
    # For each slope only its largest intercept can contribute to the envelope.
    hull = []
    starts = []
    for k, (value, neg) in sorted(best.items()):
        slope, intercept = F(k, 210), F(value, common)
        start = None
        while hull:
            prev, height, _ = hull[-1]
            start = (height - intercept) / (slope - prev)
            if len(hull) == 1 or start > starts[-1]:
                break
            hull.pop()
            starts.pop()
        hull.append((slope, intercept, -neg))
        starts.append(start)
    if not hull[0][0] < 0 < hull[-1][0]:
        raise ValueError("Expected hosts of both degree signs")
    i = next(i for i, (s, _, _) in enumerate(hull) if s >= 0)
    left, right = hull[i-1:i+1]
    lower = starts[i]
    upper = starts[i+1] if right[0] == 0 else lower
    multiplier = min(max(F(), lower), upper)
    value = right[1] + multiplier * right[0]
    if value != max(F(b, common) + multiplier * F(k, 210) for k, (b, _) in best.items()):
        raise ArithmeticError("Degree envelope does not cover every slope")
    mass = right[0] / (right[0] - left[0])
    tight = [(line, w) for line, w in ((left, mass), (right, 1-mass)) if w]
    if (sum(w for _, w in tight) != 1 or sum(line[0]*w for line, w in tight) != 0
            or sum(line[1]*w for line, w in tight) != value):
        raise ArithmeticError("The rational host mixture does not prove optimality")
    positive = hull[i+1] if right[0] == 0 else right
    if (left[0] >= 0 or positive[0] <= 0 or left[1] + lower*left[0] != value
            or positive[1] + upper*positive[0] != value):
        raise ArithmeticError("The two endpoint hosts do not prove the optimal multiplier interval")
    return dict(multiplier=str(multiplier), optimum=str(value), distinct_slopes=len(best),
                optimal_multiplier_interval=[str(lower), str(upper)],
                endpoint_hosts=[dict(host=h, slope=str(s), intercept=str(b)) for s, b, h in (left, positive)],
                witness=[dict(host=h, slope=str(s), intercept=str(b), mass=str(w))
                         for (s, b, h), w in tight])


def solve(input_path, catalog, *, optimize_multiplier=False, workers=18):
    global GAMMA, OPTIMIZE_DEGREE
    OPTIMIZE_DEGREE = optimize_multiplier
    raw = input_path.read_bytes()
    digest = sha256(raw).hexdigest()
    c = json.loads(raw)
    del raw
    assert all(not b["second"] for b in c["blocks"])
    v.validate(c)
    v.jensen_check(c)
    GAMMA = c["stationarity"]
    v.DEN = c["den"]
    v.STATION = 0
    v.FIXED_ABLATION = False
    v.T7 = list(combinations(range(7), 3))
    v.COMMON, v.PLANS, v.TABLES = v.build(c, min(workers, 8))
    v.DIS, v.ONE = (
        [
            sum(1 << j for j in range(i) if len(set(t) & set(v.T7[j])) == k)
            for i, t in enumerate(v.T7)
        ]
        for k in (0, 1)
    )
    rows = list(map(int, catalog.read_text().splitlines()))
    assert len(rows) == 1295600 and rows == sorted(set(rows))
    best = {}
    original = None
    with get_context("fork").Pool(workers) as pool:
        for local, old in pool.imap_unordered(
            price, (rows[i : i + 4000] for i in range(0, len(rows), 4000))
        ):
            if original is None or old > original:
                original = old
            for e, val in local.items():
                best[e] = max(val, best.get(e, val))
    checklog = input_path.with_name("verification.log").read_text()
    orig = F(original[0], v.COMMON)
    assert (
        "Certificate SHA-256 " + digest in checklog
        and "exact maximum " + str(orig) + " verified upper bound" in checklog
    )
    if optimize_multiplier:
        fit = optimize_degree(best, v.COMMON)
        gain = orig - F(fit["optimum"])
        assert gain >= 0
        return dict(certificate_sha256=digest, unique_hosts=len(rows), original_maximum=str(orig),
                    original_multiplier=str(F(GAMMA, v.DEN)), exact_gain=str(gain), **fit)
    lines = [
        (F(e, 35), F(val, v.COMMON) - F(e, 35), -neg)
        for e, (val, neg) in sorted(best.items())
    ]

    def upper(scale):
        return max((x + scale * y, -h) for x, y, h in lines)

    points = {F(), F(1)}
    for (a, b, _), (c, d, _) in combinations(lines, 2):
        if b != d and (c - a) / (b - d) >= 0:
            points.add((c - a) / (b - d))
    scale = min(points, key=lambda z: (upper(z)[0], z))
    value, neg = upper(F(1))
    tight = upper(scale)
    return dict(
        certificate_sha256=digest,
        unique_hosts=len(rows),
        original_maximum=str(orig),
        zero_station_maximum=str(value),
        zero_station_maximizer=-neg,
        best_common_scale=str(scale),
        rescaled_maximum=str(tight[0]),
        rescaled_witness_mask=-tight[1],
        edge_count_envelope=[[str(a), str(b), h] for a, b, h in lines],
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the audit with assertions enabled")
    p = ArgumentParser(description=__doc__)
    p.add_argument("certificate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--optimize-degree", action="store_true", help="Allow a free degree multiplier with all square weights fixed.")
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    if a.workers < 1:
        p.error("Use at least one worker")
    a.output.write_text(
        json.dumps(solve(a.certificate, HERE.parent / "working-hosts.txt",
                         optimize_multiplier=a.optimize_degree, workers=a.workers), indent=2)
        + "\n"
    )
