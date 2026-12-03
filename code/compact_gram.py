"""Re-express an incumbent in spectral directions and rescale them on all seven-vertex hosts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mosek
import numpy as np
from scipy import sparse
from search import AUXILIARY, Directions, Seven, atomic, pack_solution, weighted_gram


def weight_groups(key, terms):
    """Isolate the first eight factors and double the size of later groups."""
    start = 0
    while start < len(terms):
        stop = min(start + 1 if start < 8 else 2 * start, len(terms))
        yield key, {"terms": terms[start:stop]}
        start = stop


def best_step(scores, change, bisections):
    """Minimize the largest host score along a segment using its active slope."""
    left, right = 0.0, 1.0
    for _ in range(bisections):
        mid = (left + right) / 2
        if change[np.argmax(scores + mid * change)] < 0:
            left = mid
        else:
            right = mid
    return min((0.0, left, right, 1.0), key=lambda t: (scores + t * change).max())


def spectral_groups(candidate):
    groups = defaultdict(list)
    for key, vector, weight in candidate["terms"]:
        groups[tuple(key)].append((vector, float(weight)))
    directions = []
    for key, original in groups.items():
        gram = weighted_gram(original)
        live = np.flatnonzero(np.any(gram, axis=0))
        eigenvalues, eigenvectors = np.linalg.eigh(gram[np.ix_(live, live)])
        cutoff = max(1e-16, eigenvalues[-1] * 1e-15)
        indices = np.flatnonzero(eigenvalues > cutoff)[::-1]
        terms = []
        for k in indices:
            vector = np.zeros(len(gram))
            vector[live] = eigenvectors[:, k]
            magnitude = np.max(abs(vector))
            integer = np.rint(vector * ((1 << 42) / magnitude)).astype(np.int64)
            weight = float(eigenvalues[k] * magnitude**2)
            terms.append((integer.tolist(), weight))
        directions.extend(weight_groups(key, terms))
    if not directions:
        raise ValueError("Candidate has no positive Gram eigenvalues")
    return directions


def bounded_master(columns, slack):
    # Express changes in millionths of the initial coefficient. Every initial
    # Gram multiplier is one, so its permitted final interval is [0,2].
    unit = 10**6
    hosts, weights = columns.shape
    matrix = sparse.csr_matrix(np.column_stack((columns, -np.ones(hosts))))
    ptr = matrix.indptr.astype(np.int64)
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 4)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        task.appendvars(weights + 1)
        task.appendcons(hosts)
        task.putvarboundsliceconst(0, weights, mosek.boundkey.ra, -unit, unit)
        task.putvarbound(weights, mosek.boundkey.fr, 0.0, 0.0)
        task.putcj(weights, 1.0)
        task.putconboundslice(
            0, hosts, [mosek.boundkey.up] * hosts, np.zeros(hosts), slack * unit
        )
        task.putarowslice(0, hosts, ptr[:-1], ptr[1:], matrix.indices, matrix.data)
        task.optimize()
        status = task.getsolsta(mosek.soltype.itr)
        if status not in (mosek.solsta.optimal, mosek.solsta.unknown):
            raise ArithmeticError(f"Spectral rescaling LP returned {status}")
        proposal = np.asarray(task.getxx(mosek.soltype.itr)) / unit
    if not np.isfinite(proposal).all():
        raise ArithmeticError("Nonfinite spectral rescaling proposal")
    return proposal


def compact(cache, run, iteration, output):
    origin = json.loads((run / "origin.json").read_bytes())
    if origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0:
        raise ValueError("Expected a cold-start experiment")
    model = Seven(cache, origin["perturb"], stationarity=origin.get("stationarity", True))
    source = json.loads((run / f"incumbent-{iteration}.json").read_bytes())
    if tuple(source["aux"]) != AUXILIARY:
        raise ValueError("Unexpected auxiliary parameter")
    reference = float(source["upper"])
    dirs = Directions(model, spectral_groups(source))
    initial = np.r_[float(source["stationarity"]), np.ones(len(dirs.dirs))]
    if not model.use_stationarity and initial[0] != 0:
        raise ValueError("Unexpected degree multiplier in station-free candidate")
    del source

    def score(x):
        return model.edge + x[0] * model.station + model.scan(dirs.weighted(x[1:]))

    scores0 = score(initial)
    if abs(scores0.max() - reference) > 1e-8:
        raise ArithmeticError(
            "Spectral factors fail to reconstruct the incumbent maximum"
        )
    weights, scores = initial.copy(), scores0.copy()
    rows = json.loads((run / "witnesses" / f"round-{iteration}.json").read_bytes())
    masks = np.array([h for h, _ in rows], np.uint64)
    ids = np.searchsorted(model.hosts, masks)
    if not np.array_equal(model.hosts[ids], masks):
        raise ValueError("Unknown witness host")
    ids = np.union1d(ids, np.argpartition(scores0, -2048)[-2048:])
    for step in range(70):
        columns = np.column_stack(
            (model.station[ids], dirs.columns(model.operators(ids)))
        )
        proposal = bounded_master(columns, reference - scores0[ids])
        trial = initial + proposal[:-1]
        if not model.use_stationarity:
            trial[0] = 0.0
        trial[1:] = np.clip(trial[1:], 0.0, 2.0)
        trial_scores = score(trial)
        change = trial_scores - scores
        alpha = best_step(scores, change, 35)
        weights += alpha * (trial - weights)
        scores += alpha * change
        restricted_bound = reference + proposal[-1]
        print(
            json.dumps(
                {
                    "exchange": step,
                    "hosts": len(ids),
                    "groups": len(dirs.dirs),
                    "restricted_objective": restricted_bound,
                    "full_maximum": float(trial_scores.max()),
                    "incumbent": float(scores.max()),
                }
            ),
            flush=True,
        )
        if trial_scores.max() - restricted_bound < 2e-9:
            break
        worst = np.argpartition(trial_scores, -256)[-256:]
        enlarged = np.union1d(
            ids, worst[trial_scores[worst] > restricted_bound + 1e-10]
        )
        if len(enlarged) == len(ids):
            break
        ids = enlarged

    maximum = float(score(weights).max())
    atomic(
        output,
        pack_solution(iteration, maximum, weights[0], dirs.expanded(weights[1:])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("round", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compact(args.cache, args.run, args.round, args.output)
