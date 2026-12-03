"""Reprice both hosts and square directions starting from a run's own compact Gram factors."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import mosek
import numpy as np
from compact_gram import best_step, compact, weight_groups
from scipy import sparse
from search import (
    Directions,
    Incumbent,
    Seven,
    atomic,
    pack_solution,
    save_distribution,
)


def lineage(run, iteration, output, compact_file=None):
    def digest(path):
        with path.open("rb") as stream:
            checksum = sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(chunk)
        return checksum.hexdigest()

    return {
        "primary_round": iteration,
        "epochs": json.loads((output / "epoch.json").read_bytes())["epoch"],
        "origin_sha256": digest(run / "origin.json"),
        "incumbent_sha256": digest(run / f"incumbent-{iteration}.json"),
        "witness_sha256": digest(run / "witnesses" / f"round-{iteration}.json"),
        "compact_sha256": digest(compact_file or output / "compact.json"),
        "candidate_sha256": digest(output / "candidate.json"),
    }


def box_master(columns, weights, widths, slack, trace_row=None, *, simplex=False):
    # The last variable bounds the change in the maximum host score.
    # Solve in millionths so that small changes in the maximum are resolved.
    unit = 10**6
    rows, n = columns.shape
    matrix = sparse.csr_matrix(np.column_stack((columns * widths, -np.ones(rows))))
    ptr = matrix.indptr.astype(np.int64)
    lower = np.r_[-unit, np.maximum(-unit, -unit * weights[1:] / widths[1:])]
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 5)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.dual_simplex if simplex else mosek.optimizertype.intpnt)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        task.appendvars(n + 1)
        task.appendcons(rows)
        task.putvarboundslice(
            0, n, [mosek.boundkey.ra] * n, lower, np.full(n, unit, dtype=float)
        )
        task.putvarbound(n, mosek.boundkey.fr, 0.0, 0.0)
        task.putcj(n, 1.0)
        task.putconboundslice(
            0, rows, [mosek.boundkey.up] * rows, np.zeros(rows), unit * slack
        )
        task.putarowslice(0, rows, ptr[:-1], ptr[1:], matrix.indices, matrix.data)
        if trace_row is not None:
            # The free stationarity coefficient has zero trace. The remaining
            # entries are traces divided by the fixed working trace limit.
            task.appendcons(1)
            task.putarow(rows, np.arange(n, dtype=np.int32), trace_row * widths)
            task.putconbound(rows, mosek.boundkey.up, 0.0, unit * (1.0 - trace_row @ weights))
        result = task.optimize()
        solution = mosek.soltype.bas if simplex else mosek.soltype.itr
        status = task.getsolsta(solution)
        if status != mosek.solsta.optimal and (simplex or status != mosek.solsta.unknown):
            raise ArithmeticError(f"Box master returned {result}, {status}")
        delta = np.array(task.getxx(solution))
        mass = -np.array(task.gety(solution))[:rows]
    if not np.isfinite(delta).all() or not np.isfinite(mass).all():
        raise ArithmeticError("Nonfinite box-master solution")
    if mass.min() < -1e-5 or abs(mass.sum() - 1) > 1e-5:
        raise ArithmeticError("Box-master host multipliers do not form a distribution")
    mass = np.maximum(mass, 0.0)
    return widths * delta[:-1] / unit, delta[-1] / unit, mass / mass.sum()


def add_squares(directions, separated, seen):
    new = []
    for block, vector in separated:
        if isinstance(vector, dict):
            continue  # This exchange adds individual eigenvectors only.
        key = (block, tuple(vector))
        if key not in seen:
            seen.add(key)
            new.append((block, vector))
    directions.add(new)
    return len(new)


def additional_hosts(trial, scores, change):
    # Include endpoint maximizers and the first hosts to reach the old bound.
    worst = np.argpartition(trial, -128)[-128:]
    increasing = np.flatnonzero(change > 1e-10)
    if not len(increasing):
        return worst
    crossings = (scores.max() - scores[increasing]) / change[increasing]
    first = np.argpartition(crossings, min(len(crossings) - 1, 63))[:64]
    return np.r_[worst, increasing[first]]


def exchange(model, seed, rows, iteration, epochs, output, keep_epochs=(), exact_epochs=False):
    by_block = defaultdict(list)
    for block, vector, weight in seed["terms"]:
        by_block[tuple(block)].append((vector, float(weight)))
    items = [
        item
        for block, terms in by_block.items()
        for item in weight_groups(block, terms)
    ]
    directions = Directions(model, items)
    weights = np.r_[float(seed["stationarity"]), np.ones(len(items))]
    if not model.use_stationarity and weights[0] != 0:
        raise ValueError("Unexpected degree multiplier in a station-free exchange")
    best = float(seed["upper"])

    def score(x):
        return (
            model.edge + x[0] * model.station + model.scan(directions.weighted(x[1:]))
        )

    scores = score(weights)
    if abs(scores.max() - best) > 1e-9:
        raise ArithmeticError("Compact factors do not reproduce the source maximum")
    masks = np.array([mask for mask, _ in rows], dtype=np.uint64)
    support = np.searchsorted(model.hosts, masks)
    if np.any(support >= len(model.hosts)) or not np.array_equal(
        model.hosts[support], masks
    ):
        raise ValueError("Unknown witness host")
    mass = np.array([float(w) for _, w in rows])
    _, separated = model.price(model.operators(support), mass, 3, True, 8e-8)
    ids = np.union1d(support, np.argpartition(scores, -1024)[-1024:])
    seen = set()
    count = add_squares(directions, separated, seen)
    weights = np.r_[weights, np.zeros(count)]
    atomic(output / "candidate.json", seed)
    for epoch in range(epochs):
        start = float(scores.max())
        widths = np.r_[
            0.25,
            np.full(len(items), 0.25),
            3.0 / np.array(directions.traces[len(items) :]),
        ]
        for step in range(16):
            operators = model.operators(ids)
            columns = np.column_stack(
                (model.station[ids], directions.columns(operators))
            )
            maximum = float(scores.max())
            movement, objective, mass = box_master(
                columns, weights, widths, maximum - scores[ids]
            )
            proposal = weights + movement
            if not model.use_stationarity:
                proposal[0] = 0.0
            proposal[1:] = np.maximum(proposal[1:], 0.0)
            trial = score(proposal)
            change = trial - scores
            alpha = best_step(scores, change, 34)
            extra = additional_hosts(trial, scores, change)
            scores += alpha * change
            weights += alpha * (proposal - weights)
            achieved = float(scores.max())
            if achieved < best - 5e-10:
                best = achieved
                atomic(
                    output / "candidate.json",
                    pack_solution(
                        iteration, best, weights[0], directions.expanded(weights[1:])
                    ),
                )
            restricted = maximum + objective
            violation = float(trial.max()) - restricted
            print(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "step": step + 1,
                        "hosts": len(ids),
                        "squares": len(weights) - 1,
                        "maximum": achieved,
                        "endpoint_maximum": float(trial.max()),
                        "restricted": restricted,
                        "endpoint_violation": violation,
                        "fraction": alpha,
                    }
                ),
                flush=True,
            )
            if violation < 5e-8 or step == 15:
                break
            grown = np.union1d(ids, extra)
            if len(ids) == len(grown):
                break
            ids = grown

        eigenvalue, separated = model.price(operators, mass, 3, True, 8e-8)
        count = add_squares(directions, separated, seen)
        weights = np.r_[weights, np.zeros(count)]
        record = {
            "epoch": epoch + 1,
            "minimum_eigenvalue": eigenvalue,
            "density_gap": abs(scores.max() - model.edge[ids] @ mass),
            "stationarity": model.station[ids] @ mass,
            "added_squares": count,
            "achieved": best,
            "improvement": start - scores.max(),
        }
        print(json.dumps(record), flush=True)
        save_distribution(output / "witness.json", model.hosts, ids, mass)
        atomic(output / "epoch.json", record)
        if epoch + 1 in keep_epochs:
            checkpoint = output / "checkpoints" / str(epoch + 1)
            pending = checkpoint.with_suffix(".pending")
            pending.mkdir(parents=True)
            for name in ("candidate.json", "witness.json", "epoch.json"):
                Incumbent.link_snapshot(output / name, pending / name)
            pending.rename(checkpoint)
        if not exact_epochs and (
            len(weights) > 2300 or (count == 0 and start - scores.max() < 1e-10)
        ):
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("round", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--exact-epochs",
        action="store_true",
        help="Complete the specified budget in matched experiments, including after a stalled exchange.",
    )
    parser.add_argument(
        "--keep-epoch",
        action="append",
        type=int,
        default=[],
        help="Save the candidate and pricing witness at this intermediate exchange.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.round < 1:
        parser.error("Round and epoch budgets must be positive")
    if any(e < 1 or e >= args.epochs for e in args.keep_epoch):
        parser.error(
            "Saved intermediate epochs must lie strictly below the final budget"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("The exchange output directory must be empty")
    seed_path = args.output / "compact.json"
    compact(args.cache, args.run, args.round, seed_path)
    origin = json.loads((args.run / "origin.json").read_bytes())
    model = Seven(args.cache, origin["perturb"], stationarity=origin.get("stationarity", True))
    rows = json.loads(
        (args.run / "witnesses" / f"round-{args.round}.json").read_bytes()
    )
    exchange(
        model,
        json.loads(seed_path.read_bytes()),
        rows,
        args.round,
        args.epochs,
        args.output,
        args.keep_epoch,
        args.exact_epochs,
    )
    atomic(args.output / "lineage.json", lineage(args.run, args.round, args.output))
    for checkpoint in (args.output / "checkpoints").glob("[0-9]*"):
        atomic(
            checkpoint / "lineage.json",
            lineage(args.run, args.round, checkpoint, seed_path),
        )
