"""Refine a saved primal distribution against the same run's fixed certificate."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import mosek
import numpy as np
from scipy.linalg import eigh
from audit_working_master import sha
from search import Incumbent, Seven, atomic, save_distribution, block_pairing_rows


def separate(model, operators, mass, scale, base, shift):
    def block_cuts(key):
        block = model.blocks[key]
        op = operators[key]
        orbit = (op.T @ mass) * (block["norm"] / block["sizes"])
        matrix = orbit[block["inv"]]
        live = np.flatnonzero(np.any(matrix, axis=0))
        if not len(live):
            return 0.0, []
        values, vectors = eigh(
            matrix[np.ix_(live, live)],
            subset_by_index=(0, min(11, len(live) - 1)),
            driver="evr",
            check_finite=False,
        )
        cuts = []
        for val, subvector in zip(values, vectors.T):
            if val >= -shift:
                break
            vector = np.zeros(len(matrix))
            vector[live] = subvector
            gram = model.compress(block, np.outer(vector, vector)) * block["norm"]
            row = op @ gram
            if abs(row @ mass - val) > 2e-12:
                raise ArithmeticError(
                    "Separated direction disagrees with its eigenvalue"
                )
            direction = row * scale
            norm = np.linalg.norm(direction)
            direction /= norm
            if not any(direction @ previous > 0.99999 for previous, _ in cuts):
                cuts.append((direction, (-shift - row @ base) / norm))
        return min(0.0, float(values[0])), cuts

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(block_cuts, operators))


def put_row(task, index, coeff, kind, low, high):
    nonzero = np.flatnonzero(coeff).astype(np.int32)
    task.putarow(index, nonzero, coeff[nonzero])
    task.putconbound(index, kind, low, high)


def refine(cache, run, checkpoint, output, budget, complementarity, exchange=None, priced=None):
    if checkpoint < 1 or budget < 1:
        raise ValueError("Expected positive round and refinement budgets")
    origin = json.loads((run / "origin.json").read_bytes())
    if origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0:
        raise ValueError("Expected a cold-start experiment")
    output.mkdir(parents=True, exist_ok=True)
    witness = run / "witnesses" / f"round-{checkpoint}.json"
    candidate = run / f"incumbent-{checkpoint}.json"
    working_rows = None
    if priced is not None:
        from refine_trace_master import load_master
        state = priced / "checkpoint"
        pricing = priced / "pricing"
        capture = json.loads((state / "capture.json").read_bytes())
        primary = run / "working-masters" / str(checkpoint) / "state.json"
        if (capture["round"] != checkpoint or sha(primary) != capture.get("source_state_sha256", capture["state_sha256"])
                or json.loads((state / "origin.json").read_bytes()) != origin):
            raise ValueError("The priced working model and primary checkpoint disagree")
        declared, working_rows, trace, _, working_objective = load_master(cache, state, pricing)
        norms = np.maximum(np.max(abs(working_rows), axis=1), trace)
        if min(norms) <= 0:
            raise ValueError("Unexpected zero working column scale")
        working_rows /= norms[:, None]
        witness = pricing / "working-distribution.json"
        candidate = priced / "candidate.json"
        proof = json.loads((priced / "proof/provenance.json").read_bytes())
        if sha(candidate) != proof["source_sha256"]:
            raise ValueError("The priced candidate differs from its rationalization source")
        atomic(output / "inputs.json", dict(primary_round=checkpoint, captured_state_sha256=capture["state_sha256"],
                                           primary_origin_sha256=sha(run / "origin.json"),
                                           candidate_sha256=proof["source_sha256"], witness_sha256=sha(witness),
                                           declared_sha256=sha(pricing / "declared-hosts.json"),
                                           retained_columns=len(working_rows)))
    if exchange is not None:
        lineage = json.loads((exchange / "lineage.json").read_bytes())
        if (lineage["primary_round"] != checkpoint or lineage["origin_sha256"] != sha(run / "origin.json")
                or lineage["incumbent_sha256"] != sha(candidate) or lineage["witness_sha256"] != sha(witness)):
            raise ValueError("Exchange inputs do not belong to the specified primary checkpoint")
        witness = exchange / "witness/distribution.json"
        candidate = exchange / "candidate.json"
        report = json.loads((exchange / "witness/full-spectrum.json").read_bytes())
        if sha(witness) != report["distribution_sha256"] or sha(candidate) != lineage["candidate_sha256"]:
            raise ValueError("Exchange witness or candidate digest mismatch")
        atomic(output / "inputs.json", dict(primary_round=checkpoint, exchange_epochs=lineage["epochs"],
                                           candidate_sha256=lineage["candidate_sha256"],
                                           witness_sha256=report["distribution_sha256"],
                                           primary_origin_sha256=lineage["origin_sha256"]))
    rows = json.loads(witness.read_bytes())
    model = Seven(cache, origin["perturb"], stationarity=origin.get("stationarity", True))
    source = Incumbent(model, candidate)
    if not source.saved:
        raise ValueError("Missing certificate candidate at requested round")
    target = float(source.scores.max())
    hosts = np.array([h for h, _ in rows], dtype=np.uint64)
    original = np.searchsorted(model.hosts, hosts)
    if not np.array_equal(model.hosts[original], hosts):
        raise ValueError("Unknown witness host")
    slack = target - source.scores
    ids = np.unique(original)
    if len(ids) != len(original):
        raise ValueError("Duplicate witness host")
    if working_rows is not None:
        ids = np.searchsorted(model.hosts, declared)
        if (not np.isin(original, ids).all() or not np.array_equal(model.hosts[ids], declared)
                or abs(target-float(working_objective)) >= 1e-7):
            raise ValueError("The working support or selected objective differs from the priced model")
    elif complementarity:
        ids = np.union1d(ids, np.argsort(slack, kind="stable")[:5000])
    base = np.zeros(len(ids))
    base[np.searchsorted(ids, original)] = [float(w) for _, w in rows]
    if min(base) < -1e-8:
        raise ValueError("Starting witness has a substantial negative mass")
    base = np.maximum(base, 0)
    scale = np.sqrt(np.maximum(base, 1e-5))
    operators = model.operators(ids)
    pairing = []
    if complementarity:
        pairing = block_pairing_rows(model, source, ids, operators)

    # The variable x measures changes to individual masses, y = base + scale*x.
    # Fixed rows impose probability, stationarity and the candidate density.
    mass = base.copy()
    start = monotonic()
    best = float("inf")
    enforced = set()
    fixed = [
        (np.ones(len(ids)), 1.0, 1.0),
        (model.station[ids], 0.0, 0.0),
        (model.edge[ids] - target, 0.0, 0.0),
    ]
    if complementarity:
        limit = 5e-8
        fixed += [(slack[ids], 0.0, limit)]
        fixed.extend(
            (row, -limit / len(pairing), limit / len(pairing)) for row in pairing
        )
    with mosek.Task() as task, (output / "iterations.jsonl").open("w") as stream:
        task.putintparam(mosek.iparam.num_threads, 4)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        for param in (
            mosek.dparam.intpnt_co_tol_rel_gap,
            mosek.dparam.intpnt_co_tol_pfeas,
            mosek.dparam.intpnt_co_tol_dfeas,
        ):
            task.putdouparam(param, 1e-10)
        count = len(ids)
        task.appendvars(count)
        task.putvarboundslice(
            0, count, [mosek.boundkey.lo] * count, -base / scale, np.zeros(count)
        )
        index = np.arange(count, dtype=np.int32)
        task.putqobj(index, index, np.ones(count))
        task.appendcons(len(fixed))
        for j, (row, low, high) in enumerate(fixed):
            coeff = row * scale
            norm = np.linalg.norm(coeff)
            offset = row @ base
            if norm == 0:
                if not low <= offset <= high:
                    raise ValueError("Constant constraint is infeasible")
                continue
            kind = mosek.boundkey.fx if low == high else mosek.boundkey.ra
            put_row(
                task,
                j,
                coeff / norm,
                kind,
                (low - offset) / norm,
                (high - offset) / norm,
            )

        for iteration in range(budget + 1):
            blocks = separate(model, operators, mass, scale, base, 6e-8)
            eigenvalue = min(val for val, _ in blocks)
            residuals = {
                "negative_eigenvalue": -eigenvalue,
                "probability_sum": abs(float(mass.sum()) - 1),
                "negative_mass": max(0.0, -float(min(mass))),
                "stationarity": abs(float(model.station[ids] @ mass)),
                "density_gap": abs(float(model.edge[ids] @ mass) - target),
            }
            if complementarity:
                residuals.update(
                    average_host_slack=float(slack[ids] @ mass),
                    sum_absolute_block_pairings=float(np.abs(pairing @ mass).sum()),
                )
            if working_rows is not None:
                working_moments = working_rows @ mass
                residuals["scaled_working_cut"] = max(0., -float(working_moments.min()))
            error = max(residuals.values())
            record = {
                "iteration": iteration,
                "support": int(np.count_nonzero(mass)),
                "fixed_rows": len(fixed),
                "spectral_cuts": task.getnumcon() - len(fixed) - len(enforced),
                "residuals": residuals,
                "maximum": error,
                "seconds": monotonic() - start,
            }
            if working_rows is not None:
                record["enforced_working_cuts"] = len(enforced)
            print(json.dumps(record), file=stream, flush=True)
            if error < best:
                best = error
                save_distribution(output / "distribution.json", model.hosts, ids, mass)
                atomic(output / "best.json", record)
            if error < 7.5e-8 or iteration == budget:
                break
            new = [cut for _, cuts in blocks for cut in cuts]
            if working_rows is not None:
                for i in np.argsort(working_moments):
                    if working_moments[i] >= -4e-8:
                        break
                    if i not in enforced:
                        row = working_rows[i]
                        direction = row * scale
                        norm = np.linalg.norm(direction)
                        new.append((direction/norm, (-2e-8-row@base)/norm))
                        enforced.add(i)
            start_row = task.getnumcon()
            task.appendcons(len(new))
            for j, (direction, lower) in enumerate(new, start_row):
                put_row(task, j, direction, mosek.boundkey.lo, lower, 0.0)
            task.optimize()
            status = task.getsolsta(mosek.soltype.itr)
            if status not in (mosek.solsta.optimal, mosek.solsta.unknown):
                raise ArithmeticError(f"Refinement QP status {status}")
            x = np.array(task.getxx(mosek.soltype.itr))
            if not np.all(np.isfinite(x)):
                raise ArithmeticError("Nonfinite refinement candidate")
            mass = np.maximum(0, base + scale * x)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("round", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--complementarity", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--exchange", type=Path, help="Use the archived candidate and final witness of this checkpoint's spectral exchange.")
    source.add_argument("--priced", type=Path, help="Use the native priced distribution and enforce all retained scaled cuts on its declared hosts.")
    args = parser.parse_args()
    print(
        "Smallest measured residual",
        refine(
            args.cache,
            args.run,
            args.round,
            args.output,
            args.iterations,
            args.complementarity,
            args.exchange,
            args.priced,
        ),
    )
