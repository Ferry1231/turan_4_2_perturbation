"""Host and eigenvector generation for the seven-vertex extremal SDP."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import math
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np
from scipy import sparse

from model import T7, library
from itertools import permutations

def sector_bases(actions):
    """Orthonormal columns for the trivial, sign and one standard component of S3."""
    moves = np.asarray(actions, dtype=np.int32)
    if moves.ndim != 2 or moves.shape[0] != 6:
        raise ValueError("Expected all six root permutations in lexicographic order")
    orders = list(permutations(range(3)))
    parity = [
        (-1) ** sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3))
        for p in orders
    ]
    flip = orders.index((1, 0, 2))
    dimension = moves.shape[1]
    sectors = [[], [], []]
    seen = set()
    for flag in range(dimension):
        if flag in seen:
            continue
        orbit = np.unique(moves[:, flag])
        seen.update(orbit)
        identity = np.eye(len(orbit), dtype=np.int64)
        group = identity[np.searchsorted(orbit, moves[:, orbit])]
        trivial = group.sum(axis=0)
        signed = np.tensordot(parity, group, axes=1)
        standard = 3 * (identity + group[flip]) - trivial
        for columns, projector in zip(sectors, (trivial, signed, standard)):
            local = []
            for column in projector.T:
                v = column.copy()
                for u in local:
                    v = (u @ u) * v - (u @ v) * u
                    divisor = np.gcd.reduce(np.abs(v))
                    if divisor:
                        v //= divisor
                if np.any(v):
                    local.append(v)
                    full = np.zeros(dimension)
                    full[orbit] = v / np.linalg.norm(v)
                    columns.append(full)
    # On the standard representation a 3-cycle minus its inverse exchanges
    # the two transposition eigenspaces and has square -3I. The invariant
    # moment operator has identical spectra on those two components.
    if len(sectors[0]) + len(sectors[1]) + 2 * len(sectors[2]) != dimension:
        raise ArithmeticError("Root symmetry dimensions do not cover the flag space")
    return tuple(sparse.csr_matrix(np.stack(cols, axis=1)) for cols in sectors if cols)


def independent_modes(matrix, bases):
    """Return one orthonormal set of lifted modes per multiplicity space."""
    eigenvalues, vectors = [], []
    for basis in bases:
        left = basis.T @ matrix
        reduced = basis.T @ left.T
        values, modes = np.linalg.eigh(reduced)
        eigenvalues.extend(values)
        vectors.append((basis @ modes).T)
    order = np.argsort(eigenvalues, kind="stable")
    return np.asarray(eigenvalues)[order], np.vstack(vectors)[order]

# Fixed dyadic test value for the self-contained Jensen argument.
AUXILIARY = (9, 16)
A = float(Fraction(*AUXILIARY))


def atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    temporary.replace(path)


def save_distribution(path, hosts, ids, mass):
    atomic(path, [(int(hosts[i]), str(w)) for i, w in zip(ids, mass) if w != 0])


def popcount(values):
    return np.bitwise_count(values).astype(np.int32)


class Seven:
    def __init__(self, cache, perturb, *, symmetry_pricing=False, stationarity=True):
        self.lib = library()
        self.hosts = hosts = np.load(cache / "hosts.npy")
        self.edge = popcount(hosts) / 35
        self.use_stationarity = stationarity
        self.station = np.zeros(len(hosts))
        if stationarity:
            a = np.zeros(len(hosts), np.int32)
            b = a.copy()
            for i, t in enumerate(T7):
                present = (hosts >> i) & 1
                for count, out in [(0, a), (1, b)]:
                    mask = sum(
                        1 << j for j in range(i) if len(set(t) & set(T7[j])) == count
                    )
                    out += popcount(hosts & mask) * present.astype(np.int32)
            self.station = 3 * (a / 70 - b / 315)
        self.groups = []
        self.blocks = {}
        for group in json.loads((cache / "orbits.json").read_text()):
            codes = np.load(cache / group["file"], mmap_mode="r")
            for second in (
                [False, True]
                if perturb and (group["s"], group["l"]) == (4, 5)
                else [False]
            ):
                index = len(self.groups)
                self.groups.append((group, codes, second))
                for block in group["blocks"]:
                    with np.load(cache / block["orbit"]) as orb:
                        inv = orb["inverse"]
                        sizes = orb["sizes"]
                        reps = orb["reps"]
                    k = block["s"], block["l"], block["root"], second
                    norm = len(block["aut"]) / (
                        math.factorial(block["s"]) * group["events"]
                    )
                    self.blocks[k] = dict(
                        block, group=index, inv=inv, sizes=sizes, reps=reps, norm=norm
                    )

        self.symmetry_bases = {
            key: sector_bases(block["aut"])
            for key, block in self.blocks.items()
            if symmetry_pricing and key[:2] == (3, 5)
        }

    @staticmethod
    def compress(spec, gram):
        return np.bincount(spec["inv"].ravel(), weights=gram.ravel()) / spec["sizes"]

    def zeros(self):
        return [np.zeros(g["size"]) for g, c, s in self.groups]

    def place(self, mats, k, values):
        b = self.blocks[k]
        mats[b["group"]][b["start"] : b["start"] + b["count"]] += values

    def scan(self, mats, auxiliary=A):
        result = np.zeros(len(self.hosts))
        for mat, (group, codes, second) in zip(mats, self.groups):
            if np.any(mat):
                self.lib.evaluate(
                    len(codes),
                    group["events"],
                    codes,
                    mat,
                    auxiliary,
                    int(second),
                    result,
                )
        return result

    def operators(self, ids):
        result = {}
        for gi, (g, all_codes, second) in enumerate(self.groups):
            codes = all_codes[ids]
            marked = codes < 0
            indices = np.where(marked, ~codes, codes).ravel()
            values = (
                (A - marked.astype(float)).ravel() if second else np.ones(len(indices))
            )
            ptr = np.arange(0, indices.size + 1, codes.shape[1], dtype=np.int32)
            # Compress repeated orbit occurrences before multiplication.
            matrix = sparse.csr_matrix(
                (values, indices, ptr), shape=(len(ids), g["size"])
            )
            matrix.sum_duplicates()
            for b in g["blocks"]:
                lo = b["start"]
                k = g["s"], g["l"], b["root"], second
                result[k] = matrix[:, lo : lo + b["count"]]
        return result

    def price(
        self,
        ops,
        mass,
        perturbation_directions=3,
        refined=False,
        spectral_tolerance=None,
    ):
        def separate(k):
            b = self.blocks[k]
            by_orbit = (ops[k].T @ mass) * b["norm"] / b["sizes"]
            moment = by_orbit[b["inv"]]
            if not np.any(by_orbit):
                return 0.0, []
            limit = perturbation_directions if k[3] else 3
            if refined:
                limit = max(6, limit)
            count = min(3 * limit if refined else limit, len(moment))

            def lowest(n, matrix):
                values = np.empty(n)
                vectors = np.empty((n, len(moment)))
                if self.lib.separate_native(len(moment), matrix, n, values, vectors):
                    # The indexed LAPACK solve can fail on a cluster of
                    # eigenvalues. It has already overwritten its input.
                    if not np.all(np.isfinite(by_orbit)):
                        raise ArithmeticError("Nonfinite entries in the moment matrix")
                    spectrum, basis = np.linalg.eigh(by_orbit[b["inv"]])
                    return spectrum[:n], basis[:, :n].T
                return values, vectors

            wider = min(64, len(moment))
            can_expand = spectral_tolerance is not None and count < wider
            # DSYEVR overwrites its input. Keep the moment only if a second
            # call can reveal further violations of the stopping tolerance.
            if k in self.symmetry_bases:
                values, vectors = independent_modes(moment, self.symmetry_bases[k])
                count = min(count, len(values))
                if can_expand and values[count - 1] < -spectral_tolerance:
                    count = min(wider, len(values))
                values, vectors = values[:count], vectors[:count]
            else:
                values, vectors = lowest(count, moment.copy() if can_expand else moment)
                if can_expand and values[-1] < -spectral_tolerance:
                    values, vectors = lowest(wider, moment)
            indices = list(np.flatnonzero(values < -2e-9))
            if refined and len(b["aut"]) > 1 and len(indices) > 1:
                # Frobenius products of root-averaged outer products equal the
                # average of squared inner products with the permuted vectors.
                v = vectors[indices]
                products = sum((v[:, p] @ v.T) ** 2 for p in b["aut"])
                norms = np.sqrt(np.diag(products))
                correlations = products / norms[:, None] / norms[None, :]
                distinct = []
                for j in range(len(indices)):
                    if not distinct or np.max(correlations[j, distinct]) < 0.9999:
                        distinct.append(j)
                indices = [indices[j] for j in distinct]
            if spectral_tolerance is not None:
                limit = max(
                    limit, sum(values[j] < -spectral_tolerance for j in indices)
                )
            out = []
            tail = []
            total = sum(-values[j] for j in indices[limit:])
            for position, j in enumerate(indices):
                v = vectors[j]
                magnitude = np.max(abs(v))
                integers = np.rint(v * (1 << 24) / magnitude).astype(np.int64).tolist()
                if position < limit:
                    out.append((k, integers))
                else:
                    # Unit-L2 eigenvectors are stored at unit infinity norm.
                    tail.append((integers, float(-values[j] * magnitude**2 / total)))
            if tail:
                out.append((k, {"terms": tail}))
            return float(values[0]), out

        with ThreadPoolExecutor(max_workers=8) as pool:
            priced = list(pool.map(separate, self.blocks))
        return min(v for v, ds in priced), [item for v, ds in priced for item in ds]


class Directions:
    def __init__(self, model, initial):
        self.model = model
        self.dirs = []
        self.groups = defaultdict(list)
        self.tables = {}
        self.traces = []
        self.add(initial)

    def add(self, items):
        incoming = defaultdict(list)
        for k, item in items:
            k = tuple(k)
            position = len(self.dirs)
            incoming[k].append((position, item))
            self.groups[k].append(position)
            self.dirs.append((k, item))
            self.traces.append(0.0)
        for k, items in incoming.items():
            b = self.model.blocks[k]
            table = np.empty((b["count"], len(items)))
            for j, (position, item) in enumerate(items):
                if isinstance(item, dict):
                    gram = weighted_gram(item["terms"])
                    self.traces[position] = float(np.trace(gram))
                else:
                    v = np.asarray(item, dtype=float)
                    v /= np.max(abs(v))
                    gram = np.outer(v, v)
                    self.traces[position] = (
                        sum(x * x for x in item) / max(map(abs, item)) ** 2
                    )
                table[:, j] = self.model.compress(b, gram) * b["norm"]
            if k in self.tables:
                table = np.column_stack((self.tables[k], table))
            self.tables[k] = table

    def expanded(self, weights):
        for (k, item), w in zip(self.dirs, weights):
            if w <= 0.0:
                continue
            if isinstance(item, dict):
                for v, coefficient in item["terms"]:
                    yield k, v, w * coefficient
            else:
                yield k, item, w

    def columns(self, operators):
        n = next(iter(operators.values())).shape[0]
        columns = np.empty((n, len(self.dirs)))
        for k, idx in self.groups.items():
            columns[:, idx] = operators[k] @ self.tables[k]
        return columns

    def weighted(self, weights):
        mats = self.model.zeros()
        for k, idx in self.groups.items():
            self.model.place(mats, k, self.tables[k] @ weights[idx])
        return mats


def weighted_gram(terms):
    vectors = np.asarray([v for v, w in terms], dtype=float)
    vectors /= np.max(abs(vectors), axis=1)[:, None]
    weights = np.asarray([w for v, w in terms])
    return vectors.T @ (weights[:, None] * vectors)


def block_pairing_rows(model, source, ids, operators):
    groups = defaultdict(list)
    for (key, vector), weight in source.terms.items():
        groups[key].append((vector, weight))
    pairing = []
    for key, terms in groups.items():
        block = model.blocks[key]
        coeff = model.compress(block, weighted_gram(terms)) * block["norm"]
        pairing.append(operators[key] @ coeff)
    pairing = np.array(pairing).reshape(len(pairing), len(ids))
    scores = model.edge[ids] + source.station * model.station[ids] + pairing.sum(axis=0)
    if np.max(abs(scores - source.scores[ids])) > 2e-11:
        raise ArithmeticError("Block contributions do not reproduce the fixed certificate")
    return pairing


def complementarity_residuals(model, source, ids, operators, mass):
    pairing = block_pairing_rows(model, source, ids, operators)
    return {
        "average_host_slack": abs(float((source.scores.max() - source.scores[ids]) @ mass)),
        "sum_absolute_block_pairings": float(np.abs(pairing @ mass).sum()),
    }


def compress_master(model, dirs, weights):
    # Keep the largest individual trace contributions and recently generated
    # directions. Replace the others by their current weighted sum in each
    # block. Both the old optimal dual and its original trace remain available.
    individual = np.array([not isinstance(v, dict) for k, v in dirs.dirs])
    priority = weights * dirs.traces
    indices = np.flatnonzero(individual)
    keep = np.zeros(len(weights), dtype=bool)
    keep[indices[-256:]] = True
    if len(indices) > 1536:
        keep[indices[np.argpartition(priority[indices], -1536)[-1536:]]] = True
    else:
        keep[indices] = True
    for block in dirs.groups.values():
        idx = np.asarray(block)
        idx = idx[individual[idx]]
        if len(idx) > 16:
            idx = idx[np.argpartition(priority[idx], -16)[-16:]]
        keep[idx] = True
    merged = defaultdict(lambda: defaultdict(float))
    for key, vector, weight in dirs.expanded(np.where(keep, 0.0, weights)):
        merged[key][tuple(vector)] += weight
    retained = [d for d, flag in zip(dirs.dirs, keep) if flag]
    coefficients = weights[keep].tolist()
    for key, terms in merged.items():
        trace = sum(
            w * sum(x * x for x in v) / max(map(abs, v)) ** 2 for v, w in terms.items()
        )
        if trace > 0.0:
            retained.append(
                (key, {"terms": [(v, w / trace) for v, w in terms.items()]})
            )
            coefficients.append(trace)
    reduced = Directions(model, retained)
    coefficients = np.asarray(coefficients)
    before, after = dirs.weighted(weights), reduced.weighted(coefficients)
    # This bound covers every host, including hosts outside the working LP.
    uniform_error = sum(
        float(np.max(np.abs(a - b))) * group["events"]
        for a, b, (group, codes, second) in zip(before, after, model.groups)
    )
    trace_error = abs(float(weights @ dirs.traces - coefficients @ reduced.traces))
    if uniform_error > 1e-8 or trace_error > 1e-8:
        raise ArithmeticError("Block aggregation changed the represented certificate")
    return reduced, dict(
        before=len(weights),
        after=len(coefficients),
        bundles=len(merged),
        uniform_error=uniform_error,
        trace_error=trace_error,
    )


def pack_solution(iteration, upper, station, terms):
    return dict(
        iteration=iteration,
        upper=str(upper),
        stationarity=str(station),
        aux=list(AUXILIARY),
        terms=[(k, v, str(w)) for k, v, w in terms if w > 0],
    )


class Incumbent:
    def __init__(self, model, path, auxiliary=A, *, checkpoint=None, restore=True):
        self.path = path
        self.station = 0.0
        self.terms = {}
        self.trace = 0.0
        self.scores = model.edge.copy()
        if checkpoint is not None:
            slot = checkpoint["slot"]
            if type(slot) is not int or slot not in (0, 1):
                raise ValueError("Invalid incumbent checkpoint slot")
            self.link_snapshot(path.parent / f".incumbent-{slot}.json", path)
        self.saved = restore and path.exists()
        if not self.saved:
            return
        saved = json.loads(path.read_text())
        if not model.use_stationarity and Fraction(saved["stationarity"]) != 0:
            raise ValueError("Station-free run contains a nonzero degree multiplier")
        self.station = float(saved["stationarity"])
        self.scores += self.station * model.station
        groups = defaultdict(list)
        for k, v, w in saved["terms"]:
            k = tuple(k)
            self.terms[k, tuple(v)] = float(w)
            groups[k].append((v, float(w)))
        if checkpoint is not None:
            scores = np.load(path.parent / f".scores-{slot}.npy", allow_pickle=False)
            trace = float(checkpoint["trace"])
            if (
                scores.shape != model.edge.shape
                or scores.dtype != np.dtype(np.float64)
                or not np.all(np.isfinite(scores))
                or float(scores.max()) != checkpoint["maximum"]
                or not math.isfinite(trace)
                or trace < 0
            ):
                raise ValueError("Invalid committed incumbent scores or trace")
            self.scores = scores
            self.trace = trace
            return
        mats = model.zeros()
        for k, terms in groups.items():
            b = model.blocks[k]
            gram = weighted_gram(terms)
            self.trace += np.trace(gram)
            model.place(mats, k, model.compress(b, gram) * b["norm"])
        self.scores += model.scan(mats, auxiliary)

    @staticmethod
    def link_snapshot(source, dest):
        if dest.exists() and source.samefile(dest):
            return
        temp = dest.with_suffix(".link.tmp")
        temp.unlink(missing_ok=True)
        try:
            temp.hardlink_to(source)
        except OSError:
            shutil.copyfile(source, temp)
        temp.replace(dest)

    def checkpoint(self, iteration):
        # Write the other slot before state.json commits it. best.json can
        # already belong to the next iteration if a process was interrupted.
        slot = iteration % 2
        directory = self.path.parent
        self.link_snapshot(self.path, directory / f".incumbent-{slot}.json")
        dest = directory / f".scores-{slot}.npy"
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.save(stream, self.scores, allow_pickle=False)
        temp.replace(dest)
        return {
            "slot": slot,
            "trace": float(self.trace),
            "maximum": float(self.scores.max()),
        }

    def improve(self, iteration, scores, station, dirs, weights, previous_weight=0.0):
        delta = scores - self.scores
        left, right = 0.0, 1.0
        for _ in range(32):
            mid = (left + right) / 2
            arg = np.argmax(self.scores + mid * delta)
            if delta[arg] < 0:
                left = mid
            else:
                right = mid
        alpha = min(
            (0.0, left, right, 1.0), key=lambda x: (self.scores + x * delta).max()
        )
        if alpha or not self.saved:
            self.scores = self.scores + alpha * delta
            self.station = (1 - alpha) * self.station + alpha * station
            retained = (1 - alpha) + alpha * previous_weight
            self.trace = retained * self.trace + alpha * (weights @ dirs.traces)
            self.terms = {
                k: retained * w for k, w in self.terms.items() if retained * w > 0
            }
            for k, v, w in dirs.expanded(weights):
                if alpha:
                    entry = k, tuple(v)
                    self.terms[entry] = self.terms.get(entry, 0.0) + alpha * w
            terms = ((k, v, w) for (k, v), w in self.terms.items())
            atomic(
                self.path,
                pack_solution(iteration, float(self.scores.max()), self.station, terms),
            )
            self.saved = True


def master(
    edge, station, columns, ids, basis, iteration, trace_row=None, objective_center=None
):
    # min -edge.y, with sum y = 1, station.y = 0 and C' y >= 0.
    design = np.ascontiguousarray(
        np.column_stack((np.ones(len(edge)), station, columns))
    )
    objective = -edge
    if trace_row is not None:
        # A nonnegative auxiliary variable z has cost one and no probability
        # mass. Its dual inequality caps the total Gram trace in this master.
        design = np.vstack((design, np.r_[0.0, 0.0, trace_row]))
        objective = np.r_[objective, 1.0]
    # Scale cuts to unit maximum on these hosts. Dual multipliers are unscaled below.
    scale = np.max(abs(design), axis=0)
    scale[scale == 0] = 1
    design /= scale
    mat = sparse.csr_matrix(design)
    n, m = design.shape
    y = np.empty(n)
    multipliers = np.empty(m)
    host_status = np.full(n, 3, np.int32)  # Lower bound for new variables.
    cut_status = np.full(m, 1, np.int32)  # Basic slack for new cuts.
    warm = bool(trace_row is None and basis and basis.get("valid", True))
    if warm:
        host_status[np.searchsorted(ids, basis["ids"])] = basis["hosts"]
        cut_status[: len(basis["cuts"])] = basis["cuts"]
    solve = library().master_native
    interior = iteration >= 48
    args = (
        n,
        m,
        mat.indptr.astype(np.int64),
        mat.indices,
        mat.data,
        objective,
        y,
        multipliers,
    )
    method = 2 if interior else int(warm)

    def linear_residual():
        if not np.isfinite(y).all() or not np.isfinite(multipliers).all():
            return float("inf")
        return max(
            abs(y[: len(ids)].sum() - 1),
            max(0.0, -y.min()),
            abs(station @ y[: len(ids)]),
            max(0.0, -(design.T @ y)[2:].min(initial=0)),
            abs(objective @ y - multipliers[0]),
            max(0.0, (design @ multipliers - objective).max()),
            max(0.0, -multipliers[2:].min(initial=0)),
        )

    def solve_for(offset, factor=1.0):
        # Adding a multiple of the unit-mass equality shifts the objective
        # by a constant. Recover the original multiplier before checking KKT.
        cost = objective if offset == 0.0 else objective + offset * design[:, 0]
        if factor != 1.0:
            cost = factor * cost
        error = solve(*args[:5], cost, *args[6:], method, host_status, cut_status)
        intermediate = error == b"check intermediate LP residuals"
        if not error or intermediate:
            if factor != 1.0:
                multipliers[:] /= factor
            multipliers[0] -= offset
            if intermediate or (iteration >= 256 and method >= 2):
                error = (
                    None
                    if linear_residual() < 1e-7
                    else b"interior LP failed the recomputed residual test"
                )
        return error, intermediate

    error, intermediate = solve_for(0.0)
    shifted = False
    if error and interior and iteration >= 176:
        print(
            f"Round {iteration}: retrying the equivalent centered interior LP",
            file=sys.stderr,
            flush=True,
        )
        error, intermediate = solve_for(0.5)
        shifted = not error
    if error and interior and iteration >= 256:
        for method, name in [(3, "primal"), (4, "dual")]:
            print(
                f"Round {iteration}: retrying the centered LP in {name} form",
                file=sys.stderr,
                flush=True,
            )
            error, intermediate = solve_for(0.5)
            if not error:
                shifted = True
                break
    scaled = False
    if error and interior and iteration >= 256:
        method = 3
        print(
            f"Round {iteration}: retrying the centered primal LP with objective scale 16",
            file=sys.stderr,
            flush=True,
        )
        error, intermediate = solve_for(0.5, 16.0)
        shifted = scaled = not error
    incumbent_centered = False
    if error and interior and objective_center is not None:
        method = 3
        print(
            f"Round {iteration}: retrying the primal LP centered at the incumbent",
            file=sys.stderr,
            flush=True,
        )
        error, intermediate = solve_for(objective_center, 4.0)
        shifted = scaled = incumbent_centered = not error
    if error and method:
        print(f"Round {iteration}: retrying with simplex", file=sys.stderr, flush=True)
        method = int(warm) if interior else 0
        error, intermediate = solve_for(0.0)
    if error:
        raise RuntimeError(error.decode())
    residual = linear_residual()
    if method >= 2:
        cut_status[:] = 1
        cut_status[np.abs(multipliers) > 1e-8] = 3
    status = dict(
        ids=ids.tolist(),
        hosts=host_status[: len(ids)].tolist(),
        cuts=cut_status.tolist(),
        valid=method < 2 and trace_row is None,
        simplex=method < 2,
        solve_form={3: "primal", 4: "dual"}.get(method),
        auxiliary_slack=float(y[-1]) if trace_row is not None else 0.0,
        interior_intermediate=intermediate,
        centered_objective=shifted,
        scaled_objective=scaled,
        incumbent_centered=incumbent_centered,
    )
    return y[: len(ids)], multipliers / scale, float(residual), status


def terminal_error(stats):
    errors = (
        abs(stats["incumbent"] - stats["master"]),
        stats["incumbent_gap"],
        -stats["min_eigenvalue"],
        stats["lp_residual"],
        abs(stats.get("auxiliary_slack", 0.0)),
        abs(stats.get("average_host_slack", 0.0)),
        abs(stats.get("sum_absolute_block_pairings", 0.0)),
    )
    return max(errors) if all(math.isfinite(x) for x in errors) else math.inf


def recover_trace(path, committed):
    # Only an interrupted write can put a record beyond the committed state.
    # Preserve that tail separately so the official trace has one row per round.
    if not path.exists():
        return
    lines = path.read_bytes().splitlines(keepends=True)
    for i, line in enumerate(lines):
        try:
            number = json.loads(line)["iteration"]
        except (ValueError, KeyError):
            if i + 1 < len(lines):
                raise ValueError(f"Malformed interior record in {path}")
            number = committed + 1
        if number > committed:
            with path.with_suffix(".interrupted.jsonl").open("ab") as stream:
                stream.write(b"".join(lines[i:]))
            temporary = path.with_suffix(".recovering")
            temporary.write_bytes(b"".join(lines[:i]))
            temporary.replace(path)
            return


def execute(
    cache, out, perturb, tol, rounds, perturbation_directions=3, symmetry_pricing=False,
    stationarity=True,
):
    if not math.isfinite(tol) or tol <= 0 or rounds < 0:
        raise ValueError(
            "Expected a positive finite tolerance and nonnegative round budget"
        )
    if perturbation_directions < 1:
        raise ValueError("At least one perturbation eigenvector is required")
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model = Seven(cache, perturb, symmetry_pricing=symmetry_pricing, stationarity=stationarity)
    ids = np.flatnonzero(model.hosts == 0)
    assert len(ids) == 1
    dirs = Directions(model, [])
    state = out / "state.json"
    identity = dict(
        initial_host_masks=[0],
        initial_directions=0,
        aux=list(AUXILIARY),
        perturb=perturb,
        catalog="lexicographic-deletion-v1",
    )
    if not stationarity:
        # The native solver reserves two equality rows. A zero row imposes
        # no degree condition on the host masses.
        identity["stationarity"] = False
    if symmetry_pricing:
        identity["three_root_symmetry_pricing"] = True
    if perturbation_directions != 3:
        identity["perturbation_directions"] = perturbation_directions
    old = json.loads(state.read_text()) if state.exists() else None
    origin_path = out / "origin.json"
    if origin_path.exists():
        if json.loads(origin_path.read_text()) != identity:
            raise ValueError("Incompatible experiment origin")
    elif old or any(out.glob("*.json*")):
        raise ValueError("Missing origin in a nonempty experiment directory")
    else:
        atomic(origin_path, identity)
    if old and old.get("origin") != identity:
        raise ValueError("Incompatible checkpoint origin")
    terminal = out / "residuals.json"
    if terminal.exists():
        previous = json.loads(terminal.read_text())
        files = [
            out / name
            for name in ("converged.json", "distribution.json", "residuals.json")
        ]
        if not all(path.is_file() for path in files):
            raise ValueError("Incomplete terminal witness")
        has_pairings = "sum_absolute_block_pairings" in previous and "average_host_slack" in previous
        if terminal_error(previous) < tol and not has_pairings:
            # Recompute the newer diagnostics for a terminal saved by an earlier version.
            rows = json.loads((out / "distribution.json").read_bytes())
            masks = np.array([h for h, _ in rows], dtype=np.uint64)
            ids = np.searchsorted(model.hosts, masks)
            if np.any(ids >= len(model.hosts)) or not np.array_equal(model.hosts[ids], masks):
                raise ValueError("Unknown host in the saved terminal distribution")
            mass = np.array([float(Fraction(w)) for _, w in rows])
            selected = Incumbent(model, out / "converged.json")
            previous.update(complementarity_residuals(model, selected, ids, model.operators(ids), mass))
        if terminal_error(previous) < tol or (
            rounds and previous["iteration"] >= rounds
        ):
            return
        # Retain the earlier completed witness when refining its tolerance.
        saved = (
            out
            / "previous-terminals"
            / f"round-{previous['iteration']}-{time.time_ns()}"
        )
        temporary = saved.with_name(saved.name + ".pending")
        temporary.mkdir(parents=True)
        for path in files + [out / "certificate.json", out / "verification.log"]:
            if path.is_file():
                shutil.copy2(path, temporary / path.name)
        temporary.replace(saved)
        # residuals.json is the terminal commit marker.
        terminal.unlink()
        for path in files[:-1]:
            path.unlink()
    iteration = old["iteration"] if old else 0
    for name in ("iterations.jsonl", "compression.jsonl"):
        recover_trace(out / name, iteration)
    if old:
        ids = np.array(old["ids"], np.int32)
        dirs.add(old["directions"])
    prev_time = old["seconds"] if old else 0
    basis = old.get("basis") if old else None
    incumbent = Incumbent(
        model,
        out / "best.json",
        checkpoint=old.get("incumbent_checkpoint") if old else None,
        restore=old is not None,
    )
    last_active = np.array(
        old.get("last_active", [iteration] * len(dirs.dirs)) if old else [], np.int32
    )
    trace_limit = old.get("trace_limit", 65536.0) if old else 65536.0
    while not rounds or iteration < rounds:
        iteration += 1
        ops = model.operators(ids)
        columns = dirs.columns(ops)
        trace_row = None
        aggregate = iteration >= 128
        if aggregate:
            # The incumbent is one additional valid cut, including its free
            # stationarity term. Its coefficient is expanded before verification.
            columns = np.column_stack(
                (columns, incumbent.scores[ids] - model.edge[ids])
            )
            trace_row = np.r_[dirs.traces, incumbent.trace] / trace_limit
        y, dual, lp_error, basis = master(
            model.edge[ids],
            model.station[ids],
            columns,
            ids,
            basis,
            iteration,
            trace_row,
            objective_center=float(incumbent.scores.max()) if aggregate else None,
        )
        previous_weight = 0.0
        if aggregate:
            previous_weight = max(0.0, float(dual[-1]))
            dual = dual[:-1]
            basis["cuts"].pop()
        bound, station, *weights = dual
        if not stationarity:
            station = 0.0
        weights = np.maximum(0, weights)
        scores = (
            model.edge + station * model.station + model.scan(dirs.weighted(weights))
        )
        if aggregate:
            scores += previous_weight * (incumbent.scores - model.edge)
            station += previous_weight * incumbent.station
        high = float(max(scores))
        low = float(-bound)
        refined = iteration >= 224
        spectral_tolerance = tol if iteration >= 272 else None
        eig, new = model.price(
            ops, y, perturbation_directions, refined, spectral_tolerance
        )
        incumbent.improve(iteration, scores, station, dirs, weights, previous_weight)
        t = prev_time + time.monotonic() - started
        stats = dict(
            iteration=iteration,
            upper=high,
            master=low,
            host_violation=max(0, high - low),
            incumbent_gap=abs(incumbent.scores.max() - model.edge[ids] @ y),
            lp_method="simplex"
            if basis["simplex"]
            else ("interior-checked" if basis["interior_intermediate"] else "interior"),
            min_eigenvalue=eig,
            lp_residual=lp_error,
            incumbent=float(incumbent.scores.max()),
            hosts=len(ids),
            positive_hosts=int(sum(y > 1e-10)),
            directions=len(weights),
            positive_directions=int(sum(weights > 1e-10)),
            seconds=t,
            peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        )
        if basis.get("centered_objective"):
            stats["lp_method"] = "interior-centered"
        if basis.get("solve_form"):
            stats["lp_method"] += "-" + basis["solve_form"]
        if basis.get("scaled_objective"):
            stats["lp_method"] += "-scaled"
        if basis.get("incumbent_centered"):
            stats["lp_method"] += "-at-incumbent"
        if aggregate:
            stats.update(
                trace_limit=trace_limit,
                auxiliary_slack=basis["auxiliary_slack"],
                aggregate_weight=previous_weight,
                incumbent_trace=incumbent.trace,
            )
            if (
                basis["auxiliary_slack"] > tol
                and eig >= -10 * tol
                and iteration % 16 == 0
            ):
                trace_limit *= 2
        # With simultaneous pricing the simplex of available hosts can lag far
        # behind the new square directions. In that case solve successive host
        # restrictions for the current directions before adding more cuts.
        host_tolerance = min(1e-4, -40 * min(0.0, eig))
        if refined:
            host_tolerance = min(2e-5, -4 * eig) if eig < -tol else 0.0
            stats["priced_spectral_columns"] = len(new)
        pricing_hosts = (
            iteration >= 144
            and stats["incumbent"] - float(model.edge[ids] @ y)
            > max(tol / 2, host_tolerance)
            and high > low + tol
            and basis["auxiliary_slack"] <= tol
        )
        if iteration >= 144:
            stats["pricing_hosts_only"] = pricing_hosts
        if terminal_error(stats) < tol:
            stats.update(complementarity_residuals(model, incumbent, ids, ops, y))
        print(json.dumps(stats), flush=True)
        snapshot = iteration == rounds or iteration % 50 == 0
        if snapshot or (iteration >= 216 and iteration % 4 == 0):
            witnesses = out / "witnesses"
            witnesses.mkdir(exist_ok=True)
            save_distribution(
                witnesses / f"round-{iteration}.json", model.hosts, ids, y
            )
        if snapshot:
            atomic(
                out / f"incumbent-{iteration}.json",
                json.loads((out / "best.json").read_text()),
            )
        with (out / "iterations.jsonl").open("a") as stream:
            print(json.dumps(stats), file=stream)
        batch = 256 if pricing_hosts else 64
        worst = np.argpartition(scores, -batch)[-batch:]
        extra_hosts = worst[scores[worst] > low + tol / 4]
        if iteration >= 50:
            # Rows that first obstruct an improving step can differ from the
            # largest raw violations when the restricted dual is degenerate.
            violated = np.flatnonzero(
                scores > max(low, incumbent.scores.max()) + tol / 4
            )
            if len(violated) > 64:
                gaps = (incumbent.scores.max() - incumbent.scores[violated]) / (
                    scores[violated] - incumbent.scores[violated]
                )
                extra_hosts = np.union1d(
                    extra_hosts, violated[np.argpartition(gaps, 63)[:64]]
                )
        if (
            iteration >= 56
            and iteration % 8 == 0
            and not basis["valid"]
            and (not pricing_hosts or len(ids) >= 4200)
        ):
            keep = (
                (y > 1e-8)
                | (scores[ids] > low - 1e-5)
                | (incumbent.scores[ids] > incumbent.scores.max() - 1e-5)
                | (model.hosts[ids] == 0)
            )
            if pricing_hosts:
                keep[np.argpartition(scores[ids], -2048)[-2048:]] = True
            ids = ids[keep]
        if aggregate:
            # Keep the highest-scoring incumbent rows available for the next
            # separation even when the raw and interpolated candidates differ.
            extra_hosts = np.union1d(
                extra_hosts, np.argpartition(incumbent.scores, -256)[-256:]
            )
        enlarged = np.union1d(ids, extra_hosts)
        if pricing_hosts and len(enlarged) > len(ids):
            new = []
        ids = enlarged
        if terminal_error(stats) < tol:
            candidate = json.loads((out / "best.json").read_text())
            candidate["iteration"] = iteration
            atomic(out / "converged.json", candidate)
            save_distribution(out / "distribution.json", model.hosts, basis["ids"], y)
            atomic(out / "residuals.json", stats)
            return
        # Every generated direction is legitimate. Cutting starts again from the
        # last fully committed master after any interrupted iteration.
        significant = (
            (weights > 1e-12) if basis["valid"] else (np.array(basis["cuts"][2:]) != 1)
        )
        last_active[significant] = iteration
        if iteration >= 160 and iteration % 8 == 0 and len(weights) > 3072:
            dirs, diagnostics = compress_master(model, dirs, weights)
            with (out / "compression.jsonl").open("a") as stream:
                print(json.dumps(dict(iteration=iteration, **diagnostics)), file=stream)
            last_active = np.full(len(dirs.dirs), iteration, dtype=np.int32)
            basis = None
        elif iteration >= 50 and iteration % 8 == 0:
            # Drop old slack basic rows only. Deleting their basic slacks
            # leaves a basis for the smaller problem. Full-cone pricing continues.
            keep = (last_active >= iteration - 6) | (np.array(basis["cuts"][2:]) != 1)
            if not np.all(keep):
                retained = [d for d, save in zip(dirs.dirs, keep) if save]
                del dirs
                dirs = Directions(model, retained)
                last_active = last_active[keep]
                basis["cuts"] = (
                    basis["cuts"][:2] + np.array(basis["cuts"][2:])[keep].tolist()
                )
        dirs.add(new)
        last_active = np.r_[last_active, np.full(len(new), iteration, np.int32)]
        atomic(
            state,
            dict(
                origin=identity,
                iteration=iteration,
                seconds=t,
                ids=ids.tolist(),
                directions=dirs.dirs,
                basis=basis,
                last_active=last_active.tolist(),
                trace_limit=trace_limit,
                incumbent_checkpoint=incumbent.checkpoint(iteration),
            ),
        )
        if (out / "stop-after-checkpoint").exists():
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--without-perturbation", action="store_true")
    parser.add_argument("--without-stationarity", action="store_true",
                        help="Remove the degree equality and fix its certificate multiplier to zero")
    parser.add_argument("--tolerance", type=float, default=8e-8)
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--perturbation-directions", type=int, default=3)
    parser.add_argument(
        "--symmetry-pricing",
        action="store_true",
        help="Separate independent symmetry components in the two three-root five-vertex blocks",
    )
    args = parser.parse_args()
    execute(
        args.cache,
        args.output,
        not args.without_perturbation,
        args.tolerance,
        args.rounds,
        args.perturbation_directions,
        args.symmetry_pricing,
        not args.without_stationarity,
    )
