"""Rationalization, exact checkpoint certification, comparison, and rational residual auditing."""

import argparse
from array import array
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import hashlib
from hashlib import sha256
from itertools import combinations, permutations
import json
import math
from math import comb, factorial, isqrt
from multiprocessing import Pool, get_context
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from verify import projection, read_distribution, relabel, root_maps, triples

def invalid_number(value):
    raise ValueError(f"Expected an integer or a quoted decimal, received {value}")


def write_candidate(solution, output):
    fields = ("s", "l", "root", "second")
    blocks = {}
    # Fill the remaining legal families independently of any solver state.
    from itertools import combinations, permutations

    def flags(k):
        if k in blocks:
            return blocks[k]
        s, l, root, _second = k
        triples = list(combinations(range(l), 3))
        rootbits = [triples.index(t) for t in combinations(range(s), 3)]
        freebits = sorted(set(range(len(triples))) - set(rootbits))
        fixed = sum(((root >> j) & 1) << p for j, p in enumerate(rootbits))
        bad = [
            sum(1 << triples.index(t) for t in combinations(q, 3))
            for q in combinations(range(l), 4)
        ]
        perms = [tuple(range(s)) + p for p in permutations(range(s, l))]
        maps = [
            [triples.index(tuple(sorted(p[i] for i in t))) for t in triples]
            for p in perms
        ]
        result = set()
        for raw in range(1 << len(freebits)):
            h = fixed | sum(((raw >> j) & 1) << p for j, p in enumerate(freebits))
            if all(h & m != m for m in bad):
                result.add(
                    min(
                        sum(((h >> p) & 1) << j for j, p in enumerate(move))
                        for move in maps
                    )
                )
        blocks[k] = sorted(result)
        return blocks[k]

    den = 1 << 52
    sums = defaultdict(lambda: defaultdict(Fraction))
    for k, v, w in solution["terms"]:
        sums[tuple(k)][tuple(v)] += Fraction(w)
    selected = []
    for k, terms in sorted(sums.items()):
        rows = []
        for v, w in terms.items():
            numerator = round(w * den)
            if numerator < 0:
                raise ValueError("Negative square multiplier")
            if numerator:
                magnitude = max(map(abs, v))
                grid = 1 << 50
                # An exact rescaling cancels when the checker divides by the
                # infinity norm. Only round when the grid misses a coordinate.
                if grid % magnitude == 0:
                    vector = v
                else:
                    vector = [round(Fraction(x * grid, magnitude)) for x in v]
                divisor = math.gcd(*vector)
                if divisor > 1:
                    vector = [x // divisor for x in vector]
                rows.append([numerator, vector])
        if rows:
            selected.append(dict(zip(fields, k), flags=flags(k), terms=rows))
    # The rounding margin only proposes a target. Acceptance requires a fresh
    # integer evaluation of every row, including the proposed target comparison.
    grid = 10**11
    target = Fraction(math.ceil(Fraction(solution["upper"]) * grid) + 1, grid)
    cert = {
        "den": den,
        "aux": solution["aux"],
        "target": [target.numerator, target.denominator],
        "stationarity": round(den * Fraction(solution["stationarity"])),
        "blocks": selected,
    }
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(cert, separators=(",", ":")))
    tmp.replace(output)


# --- Proof log comparison ---

def read_proof(folder):
    return read_proof_files(
        folder / "certificate.json",
        folder / "verification.log",
        folder / "provenance.json",
    )


def read_proof_files(certificate_path, log_path, provenance=None):
    data = certificate_path.read_bytes()
    digest = sha256(data).hexdigest()
    cert = json.loads(data)
    del data
    lines = log_path.read_text().splitlines()
    if (
        not lines
        or lines[-1] != "PASS"
        or "Certificate SHA-256 " + digest not in lines
        or "Jensen coefficient < 1 verified on all legal five-vertex hosts" not in lines
        or not any(
            line.startswith(
                "raw extensions 13051375 exact rows scored 1313370 maximizer mask "
            )
            for line in lines
        )
    ):
        raise ValueError("Missing exhaustive verification of this certificate")
    if provenance is not None and provenance.exists():
        record = json.loads(provenance.read_bytes())
        if record["certificate_sha256"] != digest:
            raise ValueError("Source record and verified certificate do not match")

    def field(prefix):
        return next(line[len(prefix) :] for line in lines if line.startswith(prefix))

    value, target = field("exact maximum ").split(" verified upper bound ")
    value, target = Fraction(value), Fraction(target)
    if not value <= target == Fraction(*cert["target"]):
        raise ValueError("Maximum row, published bound and certificate target disagree")
    result = {
        "maximum": str(value),
        "target": str(target),
        "sha256": digest,
        "time_ms": int(field("elapsed milliseconds ")),
        "squares": sum(len(b["terms"]) for b in cert["blocks"]),
        "perturbation_squares": sum(
            len(b["terms"]) for b in cert["blocks"] if b["second"]
        ),
    }
    if any(line.startswith("maximum after removing") for line in lines):
        reduced = Fraction(field("maximum after removing perturbation terms "))
        result["fixed_removal_maximum"] = str(reduced)
        result["fixed_removal_difference"] = str(reduced - value)
    return result


def projected_settings(folder, proof, perturb):
    config = json.loads((folder / "inputs.json").read_bytes())
    result = json.loads((folder / "comparison.json").read_bytes())
    journal = [
        json.loads(line)
        for line in (folder / "iterations.jsonl").read_bytes().splitlines()
    ]
    if (
        result["mode"] != "psd"
        or config["perturbation"] is not perturb
        or not config["stationarity"]
        or result["certificate_sha256"] != proof["sha256"]
        or result["target"] != proof["target"]
        or result["source_certificate_sha256"] != config["certificate_sha256"]
        or result["round"] != config["primary_round"]
        or result["source_epochs"] != config["exchange_epochs"]
        or [r["step"] for r in journal] != list(range(result["pricing_steps"]))
        or not 0 < len(journal) <= config["steps"]
    ):
        raise ValueError(
            "Projected proof, exchange source, or pricing journal mismatch"
        )
    settings = {
        k: config[k]
        for k in (
            "primary_round",
            "exchange_epochs",
            "rank",
            "block_limit",
            "grow_rank",
            "rotate_incumbent",
            "steps",
            "stationarity",
        )
    }
    settings["replace_saturated_blocks"] = config.get("replace_saturated_blocks", 0)
    return settings, len(journal)


# --- Exact rational spectrum check ---

FAMILIES = ((0, 3), (1, 3), (2, 4), (3, 4), (4, 5), (1, 4), (3, 5), (5, 6))


def flag_types(s, size):
    edges = triples(size)
    root_positions = [edges.index(e) for e in triples(s)]
    extra_positions = [i for i in range(len(edges)) if i not in root_positions]
    forbidden = [
        sum(1 << edges.index(e) for e in combinations(quad, 3))
        for quad in combinations(range(size), 4)
    ]

    def embed(mask, positions):
        return sum(((mask >> i) & 1) << pos for i, pos in enumerate(positions))

    extensions = [embed(m, extra_positions) for m in range(1 << len(extra_positions))]
    free_moves = [
        relabel(size, tuple(range(s)) + p) for p in permutations(range(s, size))
    ]
    root_moves = [relabel(s, p) for p in permutations(range(s))]
    seen = set()
    for sigma in range(1 << len(root_positions)):
        if sigma in seen:
            continue
        seen.update(move(sigma) for move in root_moves)
        root = embed(sigma, root_positions)
        flags = sorted(
            {
                min(move(root | ext) for move in free_moves)
                for ext in extensions
                if all((root | ext) & q != q for q in forbidden)
            }
        )
        if flags:
            yield {"s": s, "l": size, "root": sigma, "flags": flags}


@lru_cache(maxsize=9)
def family_plan(s, size, second):
    blocks = list(flag_types(s, size))
    lookup = array("i", [-1]) * (1 << comb(size, 3))
    actions = []
    for k, block in enumerate(blocks):
        mapping, aut = root_maps(block)
        actions.append(aut)
        for f, i in mapping.items():
            lookup[f] = k << 12 | i

    edges = triples(7)
    plans = []
    events = 0
    for root in combinations(range(7), s):
        rest = tuple(v for v in range(7) if v not in root)
        free = list(combinations(rest, size - s))
        maps = [
            projection(
                [edges.index(tuple(sorted(order[i] for i in e))) for e in triples(size)]
            )
            for order in (root + group for group in free)
        ]
        pairs = [
            (i, j)
            for i, j in combinations(range(len(free)), 2)
            if set(free[i]).isdisjoint(free[j])
        ]
        outside = (1 << edges.index(rest)) if second else 0
        plans.append((maps, pairs, outside))
        events += len(pairs)

    return blocks, actions, lookup, plans, events


def family_counts(s, size, masses, denominator, second):
    blocks, actions, lookup, plans, events = family_plan(s, size, second)
    counts = [defaultdict(int) for _ in blocks]
    for mask, mass in masses:
        for maps, pairs, outside in plans:
            flags = [lookup[move(mask)] for move in maps]
            block = flags[0] >> 12
            if block < 0 or any(f >> 12 != block for f in flags[1:]):
                raise ArithmeticError("Invalid common root")
            weight = mass * (9 - 16 * bool(mask & outside)) if second else mass
            data = counts[block]
            ids = [f & 4095 for f in flags]
            for i, j in pairs:
                a, b = ids[i], ids[j]
                data[(a, b) if a <= b else (b, a)] += weight

    divisor = 2 * events * factorial(s) * denominator * (16 if second else 1)
    return blocks, actions, counts, divisor


def root_matrix(block, actions, entries):
    dim = len(block["flags"])
    matrix = [[0] * dim for _ in range(dim)]
    for (a, b), weight in entries.items():
        for perm in actions:
            i, j = perm[a], perm[b]
            matrix[i][j] += weight
            matrix[j][i] += weight
    return matrix


def family_matrices(s, size, masses, denominator, second):
    blocks, actions, counts, divisor = family_counts(s, size, masses, denominator, second)
    for block, permutations, entries in zip(blocks, actions, counts, strict=True):
        yield block, root_matrix(block, permutations, entries), divisor


def certify_shift(matrix, denominator, shift, bits=50):
    """Certify 2^(2 bits) (M + shift I) = L L^t + R with R strictly diagonally dominant."""
    n = len(matrix)
    if denominator <= 0 or shift <= 0 or bits <= 0 or n == 0:
        raise ValueError("Expected positive scale, shift, precision and dimension")
    if any(len(row) != n for row in matrix) or any(
        matrix[i][j] != matrix[j][i] for i in range(n) for j in range(i)
    ):
        raise ValueError("Expected a symmetric square matrix")
    live = [i for i, row in enumerate(matrix) if any(row)]
    if len(live) != n:
        if not live:
            return shift
        reduced = [[matrix[i][j] for j in live] for i in live]
        margin = certify_shift(reduced, denominator, shift, bits)
        return min(shift, margin) if margin is not None else None

    # Approximate a factor at a slightly smaller shift. All subsequent tests
    # apply to the original rational shift and do not assume rounding is benign.
    scale = 1 << (2 * bits)
    divisor = denominator * shift.denominator * 100000
    multiplier = scale * shift.denominator * 100000
    delta = scale * shift.numerator * denominator * 100000
    buffer = delta // 100000
    limit = 4 << bits
    bias = n * limit**2
    width = ((2 * bias).bit_length() + 7) // 8
    base = 1 << (8 * width)
    ones = (base**n - 1) // (base - 1)
    offset = bias * ones
    rows = [[] for _ in matrix]
    columns = []
    surplus = [0] * n
    for k, row in enumerate(matrix):
        packed = offset + sum(x * col for x, col in zip(rows[k], columns) if x)
        raw = packed.to_bytes(n * width, "little")
        dots = [
            int.from_bytes(raw[j : j + width], "little") - bias
            for j in range(k * width, n * width, width)
        ]
        diagonal = row[k] * multiplier + delta - dots[0] * divisor
        pivot_squared = (diagonal - buffer) // divisor
        if pivot_squared <= 0:
            return None
        pivot = isqrt(pivot_squared)
        if pivot > limit:
            return None
        surplus[k] += diagonal - pivot**2 * divisor
        column = [0] * k + [pivot]
        pivot_units = pivot * divisor
        for i in range(k + 1, n):
            entry = row[i] * multiplier - dots[i - k] * divisor
            value = (2 * entry + pivot_units) // (2 * pivot_units)
            if abs(value) > limit:
                return None
            rows[i].append(value)
            column.append(value)
            error = abs(entry - value * pivot_units)
            surplus[i] -= error
            surplus[k] -= error
        digits = b"".join((v + limit).to_bytes(width, "little") for v in column)
        columns.append(int.from_bytes(digits, "little") - limit * ones)
    minimum = min(surplus)
    return Fraction(minimum, scale * divisor) if minimum > 0 else None


def check_family(job):
    s, size, second, masses, denominator, shift = job
    checks = []
    for block, matrix, divisor in family_matrices(s, size, masses, denominator, second):
        margin = certify_shift(matrix, divisor, shift)
        checks.append(
            {
                "root_size": s,
                "flag_size": size,
                "root_mask": block["root"],
                "perturbation": second,
                "dimension": len(matrix),
                "positive_residual_margin": str(margin) if margin is not None else None,
            }
        )
    return checks


def check_spectrum(distribution, shift, with_root, workers):
    if workers < 1 or shift <= 0:
        raise ValueError("Expected positive shift and worker count")
    rows, weights, denominator, digest = read_distribution(distribution)
    masses = [
        (row[0], w.numerator * (denominator // w.denominator))
        for row, w in zip(rows, weights)
    ]
    families = [(s, size, False) for s, size in FAMILIES]
    if with_root:
        families.append((4, 5, True))
    jobs = [
        (s, size, second, masses, denominator, shift) for s, size, second in families
    ]
    with Pool(min(workers, len(jobs))) as pool:
        blocks = [b for family in pool.map(check_family, jobs) for b in family]
    if len(blocks) != (39 if with_root else 35):
        raise ArithmeticError("Unexpected number of moment blocks")
    return {
        "distribution_sha256": digest,
        "strict_lower_bound": str(-shift),
        "precision_bits": 50,
        "blocks": blocks,
        "all_above_bound": all(
            b["positive_residual_margin"] is not None for b in blocks
        ),
    }


# --- Rational primal-dual residual audit ---

def audit(
    distribution, certificate, log, tolerance, with_root, workers, pairing_log=None,
    *, enforce_stationarity=True
):
    proof = read_proof_files(certificate, log)
    cert = json.loads(certificate.read_bytes())
    if cert["aux"] != [9, 16] or (proof["perturbation_squares"] and not with_root):
        raise ValueError("Certificate and requested model do not match")
    if not enforce_stationarity and cert["stationarity"] != 0:
        raise ValueError("A station-free audit requires zero degree multiplier")

    rows, weights, denominator, digest = read_distribution(distribution)
    edges = triples(7)
    pair_masks = [
        [
            sum(1 << j for j in range(i) if len(set(e) & set(edges[j])) == common)
            for i, e in enumerate(edges)
        ]
        for common in (0, 1)
    ]
    edge_sum = station_sum = 0
    for (mask, _), weight in zip(rows, weights):
        mass = weight.numerator * (denominator // weight.denominator)
        edge_sum += mass * mask.bit_count()
        pairs0, pairs1 = [
            sum(
                (mask & other).bit_count()
                for i, other in enumerate(family)
                if mask >> i & 1
            )
            for family in pair_masks
        ]
        station_sum += mass * (9 * pairs0 - 2 * pairs1)
    density = Fraction(edge_sum, 35 * denominator)
    raw_stationarity = Fraction(station_sum, 210 * denominator)
    residuals = {
        "probability_sum": abs(sum(weights) - 1),
        "negative_mass": max(0, -min(weights)),
        **({"stationarity": abs(raw_stationarity)} if enforce_stationarity else {}),
        "certificate_maximum_minus_density_abs": abs(
            Fraction(proof["maximum"]) - density
        ),
        "published_target_minus_density_abs": abs(Fraction(proof["target"]) - density),
    }
    if pairing_log is not None:
        text = pairing_log.read_text()
        pairing = json.loads(text[text.index("{") :])
        if (
            pairing["distribution_sha256"] != digest
            or pairing["certificate_sha256"] != proof["sha256"]
            or Fraction(pairing["target"]) != Fraction(proof["target"])
            or Fraction(pairing["density"]) != density
            or pairing["support"] != len(weights)
            or Fraction(pairing["total_mass"]) != sum(weights)
            or Fraction(pairing["minimum_mass"]) != min(weights)
        ):
            raise ValueError(
                "Pairing log does not match the audited certificate and distribution"
            )
        block_fields = ("s", "l", "root", "second")
        keys = lambda blocks: [tuple(b[f] for f in block_fields) for b in blocks]
        if sorted(keys(pairing["block_pairings"])) != sorted(keys(cert["blocks"])):
            raise ValueError("Pairing log contains different certificate blocks")
        values = [Fraction(b["value"]) for b in pairing["block_pairings"]]
        total = sum(map(abs, values))
        slack = Fraction(pairing["average_host_slack"])
        degree = Fraction(cert["stationarity"], cert["den"]) * raw_stationarity
        perturbation = sum(x for x, b in zip(values, pairing["block_pairings"]) if b["second"])
        if (total != Fraction(pairing["sum_absolute_block_pairings"])
                or degree != Fraction(pairing["stationarity_contribution"])
                or perturbation != Fraction(pairing["perturbation_square_contribution"])
                or sum(values) - perturbation != Fraction(pairing["ordinary_square_contribution"])
                or slack + sum(values) + degree != sum(weights) * Fraction(proof["target"]) - density):
            raise ArithmeticError("Inconsistent exact complementarity decomposition")
        residuals.update(
            average_host_slack=abs(slack), sum_absolute_block_pairings=total
        )
    spectrum = check_spectrum(distribution, tolerance, with_root, workers)
    if spectrum["distribution_sha256"] != digest:
        raise ArithmeticError("Distribution changed during audit")
    return {
        "certificate_sha256": proof["sha256"],
        "distribution_sha256": digest,
        "certificate_maximum": proof["maximum"],
        "published_target": proof["target"],
        "density": str(density),
        **({} if enforce_stationarity else {"degree_equality_enforced": False, "raw_degree_moment": str(raw_stationarity)}),
        "tolerance": str(tolerance),
        "scalar_residuals": {k: str(v) for k, v in residuals.items()},
        "spectrum": spectrum,
        "within_tolerance": all(v < tolerance for v in residuals.values())
        and spectrum["all_above_bound"],
    }


def run_checkpoint_proof(candidate, dest, extra_verify_args=()):
    """Rationalize a search candidate and run the standalone integer verifier."""
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest, prefix=".checking-") as stage_str:
        stage = Path(stage_str)
        data = candidate.read_bytes()
        solution = json.loads(data, parse_float=invalid_number, parse_constant=invalid_number)
        cert_path = stage / "certificate.json"
        write_candidate(solution, cert_path)
        record = {
            "source_file": candidate.name,
            "source_sha256": hashlib.sha256(data).hexdigest(),
            "solution_iteration": solution["iteration"],
            "certificate_sha256": hashlib.sha256(cert_path.read_bytes()).hexdigest(),
        }
        prov_path = stage / "provenance.json"
        prov_path.write_text(json.dumps(record, indent=2) + "\n")
        verify_script = Path(__file__).resolve().parent / "verify.py"
        log_path = stage / "verification.log"
        with log_path.open("w") as out_f:
            subprocess.run(
                [sys.executable, "-I", str(verify_script), str(cert_path), *extra_verify_args],
                stdout=out_f,
                check=True,
            )
        lines = log_path.read_text().splitlines()
        if not lines or lines[-1] != "PASS":
            raise RuntimeError(f"Independent verification did not end in PASS for {candidate}")
        cert_path.replace(dest / "certificate.json")
        prov_path.replace(dest / "provenance.json")
        log_path.replace(dest / "verification.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rat = sub.add_parser("rationalize", help="Rationalize a candidate JSON to an integer certificate.")
    p_rat.add_argument("solution", type=Path)
    p_rat.add_argument("output", type=Path)
    p_rat.add_argument("--provenance", type=Path)

    p_prf = sub.add_parser("proof", help="Rationalize and independently verify a candidate checkpoint.")
    p_prf.add_argument("candidate", type=Path)
    p_prf.add_argument("dest", type=Path)
    p_prf.add_argument("--fixed-ablation", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare independently verified with-root and without-root proofs.")
    p_cmp.add_argument("study", type=Path)
    p_cmp.add_argument("output", type=Path)
    p_cmp.add_argument("--projected", action="store_true")

    p_aud = sub.add_parser("audit-pair", help="Audit physical residuals of a rational host distribution.")
    p_aud.add_argument("distribution", type=Path)
    p_aud.add_argument("certificate", type=Path)
    p_aud.add_argument("verification_log", type=Path)
    p_aud.add_argument("--tolerance", type=Fraction, default=Fraction(1, 10**7))
    p_aud.add_argument("--without-perturbation", action="store_true")
    p_aud.add_argument("--without-stationarity", action="store_true")
    p_aud.add_argument("--workers", type=int, default=4)
    p_aud.add_argument("--pairing-log", type=Path)

    args = parser.parse_args()
    if args.cmd == "rationalize":
        data = args.solution.read_bytes()
        solution = json.loads(data, parse_float=invalid_number, parse_constant=invalid_number)
        write_candidate(solution, args.output)
        if args.provenance is not None:
            record = {
                "source_file": args.solution.name,
                "source_sha256": hashlib.sha256(data).hexdigest(),
                "solution_iteration": solution["iteration"],
                "certificate_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            }
            args.provenance.write_text(json.dumps(record, indent=2) + "\n")
    elif args.cmd == "proof":
        extra = ("--fixed-ablation",) if args.fixed_ablation else ()
        run_checkpoint_proof(args.candidate, args.dest, extra)
    elif args.cmd == "compare":
        on = read_proof(args.study / "with-root")
        off = read_proof(args.study / "without-root")
        assert off["perturbation_squares"] == 0 and "fixed_removal_maximum" in on
        report = {
            "with_root": on,
            "without_root": off,
            "achieved_maximum_difference": str(Fraction(off["maximum"]) - Fraction(on["maximum"])),
            "rounded_target_difference": str(Fraction(off["target"]) - Fraction(on["target"])),
        }
        if args.projected:
            settings, on_steps = projected_settings(args.study / "with-root", on, True)
            other, off_steps = projected_settings(args.study / "without-root", off, False)
            if settings != other:
                raise ValueError("The projected arms use different solver budgets or settings")
            report.update(shared_settings=settings, completed_steps={"with-root": on_steps, "without-root": off_steps})
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    elif args.cmd == "audit-pair":
        result = audit(
            args.distribution,
            args.certificate,
            args.verification_log,
            args.tolerance,
            not args.without_perturbation,
            args.workers,
            args.pairing_log,
            enforce_stationarity=not args.without_stationarity,
        )
        print(json.dumps(result, indent=2))
        if not result["within_tolerance"]:
            raise SystemExit(1)
