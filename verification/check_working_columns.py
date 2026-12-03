"""Prove bounds on all scaled primal cuts of a saved working master using integers."""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path

from check_full_spectrum import FAMILIES, family_counts, root_matrix
from independent_verify import read_distribution, triples


class QuadraticForm:
    def __init__(self, matrix):
        self.dimension = len(matrix)
        self.terms = [(i, j, x if i == j else 2 * x)
                      for i, row in enumerate(matrix) for j, x in enumerate(row[:i + 1]) if x]
        self.matrix = matrix if len(self.terms) > 4 * self.dimension else None
        self.maximum = max((abs(x) for _, _, x in self.terms), default=0)
        self.packed = {}

    def evaluate(self, v):
        n = self.dimension
        if len(v) != n:
            raise ValueError("Incorrect number of flag coordinates")
        if self.matrix is None:
            return sum(c * v[i] * v[j] for i, j, c in self.terms)
        maximum = max(map(abs, v))
        bound = self.maximum * n * n * maximum**2
        width = max(1, ((4 * bound + 1).bit_length() + 7) // 8)
        bits = 8 * width
        if width not in self.packed:
            unit = ((1 << (bits * n)) - 1) // ((1 << bits) - 1)
            rows = [int.from_bytes(b"".join((x + self.maximum).to_bytes(width, "little") for x in row), "little")
                    - self.maximum * unit for row in self.matrix]
            self.packed[width] = unit, rows
        unit, rows = self.packed[width]
        reverse = int.from_bytes(b"".join((x + maximum).to_bytes(width, "little") for x in reversed(v)), "little")
        polynomial = sum(x * row for x, row in zip(v, rows)) * (reverse - maximum * unit)
        # The middle coefficient is v^T M v. Every signed convolution coefficient
        # has magnitude <= bound, so nearest-digit decoding handles negative carries.
        shift = bits * (n - 1)
        centered = (polynomial + ((1 << shift) // 2)) >> shift
        digit = centered % (1 << bits)
        return digit - (1 << bits) if digit >= 1 << (bits - 1) else digit


def check_family(job):
    family, index = job
    s, size, second = family
    data = SHARED_FAMILY if index is not None else family_counts(s, size, MASSES, MASS_DEN, second)
    blocks, actions, counts, den = data
    roots = {block["root"] for block in blocks}
    if any((k[0], k[1], k[3]) == family and k[2] not in roots for k in set(COLUMNS) | set(INC_TERMS)):
        raise ValueError("Unexpected root in a retained square")

    @lru_cache(maxsize=32)
    def at_host(mask):
        return family_counts(s, size, [(mask, 1)], 1, second)

    def point_form(mask, index):
        _, permutations, entries, divisor = at_host(mask)
        coefficients = defaultdict(int)
        for (a, b), weight in entries[index].items():
            for perm in permutations[index]:
                i, j = perm[a], perm[b]
                coefficients[min(i, j), max(i, j)] += 2 * weight
        return tuple((i, j, c) for (i, j), c in coefficients.items() if c), divisor

    def point_value(terms, vector):
        return sum(c * vector[i] * vector[j] for i, j, c in terms)

    checked = []
    root_indices = range(len(blocks)) if index is None else (index,)
    for iroot in root_indices:
        block = blocks[iroot]
        root = block["root"]
        key = s, size, root, second
        average = QuadraticForm(root_matrix(block, actions[iroot], counts[iroot]))
        aggregate_form, aggregate_den = point_form(INC_HOST, iroot)

        @lru_cache(maxsize=None)
        def mean_trace(vector):
            norm = max(map(abs, vector))**2
            if not norm:
                raise ValueError("Zero square vector")
            return (Fraction(average.evaluate(vector), norm * den),
                    Fraction(sum(x*x for x in vector), norm))

        for i, item in COLUMNS[key]:
            terms = item["terms"] if isinstance(item, dict) else [(item, 1)]
            mean = trace = value = Fraction()
            form, point_den = point_form(SCALE_HOSTS[i], iroot)
            for v, weight in terms:
                weight = Fraction(weight)
                if weight < 0:
                    raise ValueError("Negative retained square multiplier")
                a, t = mean_trace(tuple(v))
                mean += weight * a
                trace += weight * t
                value += weight * Fraction(point_value(form, v), max(map(abs, v))**2 * point_den)
            checked.append((i, mean, trace, value))
        mean = trace = value = Fraction()
        for v, weight in INC_TERMS[key]:
            a, t = mean_trace(tuple(v))
            mean += weight * a
            trace += weight * t
            value += weight * Fraction(point_value(aggregate_form, v), max(map(abs, v))**2 * aggregate_den)
        checked.append((-1, mean, trace, value))
        mean_trace.cache_clear()
    return checked


def stationarity(host):
    edges = [e for i, e in enumerate(EDGES) if host >> i & 1]
    sizes = [len(a & b) for a, b in combinations(edges, 2)]
    return Fraction(9 * sizes.count(0) - 2 * sizes.count(1), 210)


def audit(checkpoint, distribution, declared, probes, dual_path, catalog, workers, tolerance,
          *, independent_primal=False):
    global MASSES, MASS_DEN, COLUMNS, SCALE_HOSTS, INC_TERMS, INC_HOST, EDGES, SHARED_FAMILY
    if workers < 1 or not 0 < tolerance <= Fraction(1, 10**7):
        raise ValueError("Invalid worker count or tolerance")
    raw = (checkpoint / "state.json").read_bytes()
    state_hash = sha256(raw).hexdigest()
    state = json.loads(raw, parse_float=Fraction)
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    source = json.loads(probes.read_bytes())
    dual = json.loads(dual_path.read_bytes(), parse_float=Fraction)
    origin = state["origin"]
    if (origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0
            or origin["aux"] != [9, 16] or state["iteration"] != capture["round"]
            or state["incumbent_checkpoint"]["slot"] != capture["slot"]
            or any(r["state_sha256"] != state_hash for r in (source, capture, dual))):
        raise ValueError("Inconsistent state or provenance")
    raw = (checkpoint / f".incumbent-{capture['slot']}.json").read_bytes()
    if sha256(raw).hexdigest() != capture["incumbent_sha256"]:
        raise ValueError("Incumbent hash mismatch")
    previous = json.loads(raw, parse_float=Fraction)
    del raw
    if previous["aux"] != origin["aux"] or origin != json.loads((checkpoint / "origin.json").read_bytes()):
        raise ValueError("Inconsistent auxiliary or cold-start origin")
    rows, weights, MASS_DEN, witness_hash = read_distribution(distribution)
    if ((not independent_primal and witness_hash != dual["distribution_sha256"])
            or min(weights) < 0 or sum(weights) != 1):
        raise ValueError("Expected the named nonnegative unit-mass witness")
    raw = declared.read_bytes()
    declared_hash = sha256(raw).hexdigest()
    masks = json.loads(raw)
    active = set(masks)
    if (source["declared_sha256"] != declared_hash or masks != sorted(active)
            or any(h not in active for h, _ in rows)):
        raise ValueError("Inconsistent declared support")
    EDGES = list(map(set, triples(7)))
    forbidden = [sum(1 << i for i, e in enumerate(EDGES) if e <= set(c)) for c in combinations(range(7), 4)]
    if any(type(h) is not int or not 0 <= h < 1 << 35 or any(h & f == f for f in forbidden) for h in masks):
        raise ValueError("Illegal declared host")
    committed = set(state["ids"])
    selected, digest = set(), sha256()
    unmatched = active.copy()
    previous_mask, count = -1, 0
    with catalog.open("rb") as stream:
        for line in stream:
            mask = int(line)
            if not previous_mask < mask < 1 << 35:
                raise ValueError("Expected strictly increasing seven-vertex masks")
            if count in committed:
                selected.add(mask)
            unmatched.discard(mask)
            digest.update(mask.to_bytes(8, "little"))
            previous_mask = mask
            count += 1
    if (count != 1295600 or digest.hexdigest() != "62e2a79f035b6314336cfc625c92ee7df03292ab7cb9d910d5ed20eb245fff7f"
            or unmatched or len(selected) != len(committed) or not selected <= active):
        raise ValueError("Invalid catalogue, undeclared committed row or unknown host representative")
    MASSES = [(h, w.numerator * (MASS_DEN // w.denominator)) for (h, _), w in zip(rows, weights)]
    SCALE_HOSTS = source["square_hosts"]
    INC_HOST = source["incumbent_host"]
    directions = state["directions"]
    if len(SCALE_HOSTS) != len(directions) or not set(SCALE_HOSTS + [INC_HOST]) <= active:
        raise ValueError("Missing or invalid normalization probe")
    COLUMNS, INC_TERMS = defaultdict(list), defaultdict(list)
    for i, (k, item) in enumerate(directions):
        COLUMNS[tuple(k)].append((i, item))
    for k, v, w in previous["terms"]:
        if Fraction(w) <= 0:
            raise ValueError("Expected a positive incumbent square weight")
        INC_TERMS[tuple(k)].append((v, Fraction(w)))
    families = [(s, l, False) for s, l in FAMILIES]
    if origin["perturb"]:
        families.append((4, 5, True))
    if any((k[0], k[1], k[3]) not in families for k in set(COLUMNS) | set(INC_TERMS)):
        raise ValueError("Unexpected moment family")
    moment = sum(stationarity(h)*w for (h, _), w in zip(rows, weights))
    multiplier = Fraction(previous["stationarity"])
    stationarity_enabled = origin.get("stationarity", True)
    if not stationarity_enabled and (multiplier or Fraction(dual["extra_stationarity"])):
        raise ValueError("Nonzero degree multiplier in a station-free working model")
    aggregate = [multiplier * moment, Fraction(), multiplier * stationarity(INC_HOST)]
    columns = {}
    jobs = [(family, None) for family in families]
    SHARED_FAMILY = None
    if workers > 1:
        # Count the largest family once. Fork makes these read-only counts
        # available to each root job without serializing a dense matrix.
        large = (5, 6, False)
        SHARED_FAMILY = family_counts(5, 6, MASSES, MASS_DEN, False)
        blocks = SHARED_FAMILY[0]
        def work(i):
            block = blocks[i]
            key = 5, 6, block["root"], False
            vectors = len(INC_TERMS[key]) + sum(len(item["terms"]) if isinstance(item, dict) else 1
                                                for _, item in COLUMNS[key])
            return len(block["flags"])**2 * (1 + vectors)
        jobs = [(large, i) for i in sorted(range(len(blocks)), key=work, reverse=True)] + [
            job for job in jobs if job[0] != large]
    try:
        with get_context("fork").Pool(min(workers, len(jobs))) as pool:
            for group in pool.imap_unordered(check_family, jobs):
                for i, mean, trace, point in group:
                    if i < 0:
                        aggregate = [a+b for a, b in zip(aggregate, (mean, trace, point))]
                    elif i in columns:
                        raise ValueError("Duplicate working square")
                    else:
                        columns[i] = mean, trace, point
    finally:
        SHARED_FAMILY = None
    if set(columns) != set(range(len(directions))):
        raise ValueError("Missing working square")
    cap = Fraction(state["trace_limit"])
    if cap <= 0:
        raise ValueError("Invalid trace cap")
    columns[len(directions)] = aggregate
    upper = Fraction()
    worst = None
    for i, (mean, trace, point) in sorted(columns.items()):
        # Both quantities occur in the normalization maximum of this working LP.
        lower = max(abs(point), trace / cap)
        if lower == 0:
            if mean or trace:
                raise ValueError("No positive lower bound for a nonzero column scale")
            continue
        error = max(0, -mean) / lower
        if worst is None or error > upper:
            upper, worst = error, i
    indices = dual["selected_indices"]
    coefs = list(map(Fraction, dual["weights"]))
    if (len(indices) + 1 != len(coefs) or min(coefs) < 0 or len(set(indices)) != len(indices)
            or any(type(i) is not int or not 0 <= i < len(directions) for i in indices)):
        raise ValueError("Invalid retained dual")
    trace = coefs[0]*aggregate[1] + sum(c*columns[i][1] for c, i in zip(coefs[1:], indices))
    density = sum(h.bit_count()*w for (h, _), w in zip(rows, weights)) / 35
    trace_violation = max(0, trace/cap - 1)
    report = dict(state_sha256=state_hash, distribution_sha256=witness_hash, declared_sha256=declared_hash,
                probes_sha256=sha256(probes.read_bytes()).hexdigest(), dual_sha256=sha256(dual_path.read_bytes()).hexdigest(),
                declared_hosts=len(active), checked_columns=len(columns), trace_slack=0,
                worst_column=worst, scaled_violation_upper_bound=str(upper),
                stationarity=str(moment), density=str(density), dual_trace=str(trace), trace_cap=str(cap),
                dual_trace_violation=str(trace_violation), tolerance=str(tolerance),
                within_tolerance=max(upper, abs(moment) if stationarity_enabled else 0, trace_violation) < tolerance)
    if independent_primal:
        if (stationarity_enabled and moment) or trace_violation:
            raise ValueError("The degree equality or dual trace constraint fails exactly")
        slack = Fraction()
        for mean, column_trace, _ in columns.values():
            if column_trace < 0 or (column_trace == 0 and mean < 0):
                raise ValueError("The column cannot be repaired by a nonnegative trace slack")
            if column_trace:
                slack = max(slack, -mean * cap / column_trace)
        report["feasible_trace_slack"] = str(slack)
        report["feasible_primal_objective"] = str(density - slack)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "distribution", "declared", "probes", "dual", "catalog"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tolerance", type=Fraction, default=Fraction(1, 10**7))
    args = parser.parse_args()
    result = audit(args.checkpoint, args.distribution, args.declared, args.probes, args.dual,
                   args.catalog, args.workers, args.tolerance)
    print(json.dumps(result, indent=2))
    if not result["within_tolerance"]:
        raise SystemExit(1)
