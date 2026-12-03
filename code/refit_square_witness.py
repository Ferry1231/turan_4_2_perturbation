"""Find a host distribution testing independent rescaling of all squares of an ordinary certificate."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import mosek
import numpy as np

from block_rescaling_witness import rational_masses
from refine_priced_witness import append_rows
from search import Seven, atomic, weighted_gram


def square_rows(model, ids, certificate):
    operators = model.operators(ids)
    for block in certificate["blocks"]:
        key = tuple(block[f] for f in ("s", "l", "root", "second"))
        spec = model.blocks[key]
        if key[-1] or block["flags"] != spec["flags"]:
            raise ValueError("Expected matching ordinary flags")
        op = operators[key]
        live = np.unique(op.indices)
        op = op[:, live]
        dim = len(spec["flags"])
        a, b = np.divmod(spec["reps"][live], dim)
        aut = np.asarray(spec["aut"])
        terms = block["terms"]
        for begin in range(0, len(terms), 16):
            vectors = np.array([v for _, v in terms[begin:begin+16]], dtype=float)
            vectors /= np.max(abs(vectors), axis=1)[:, None]
            table = np.zeros((len(vectors), len(live)))
            for perm in aut:
                table += vectors[:, perm[a]] * vectors[:, perm[b]]
            table *= spec["norm"] / len(aut)
            if begin == 0:
                check = model.compress(spec, np.outer(vectors[0], vectors[0]))[live] * spec["norm"]
                if np.max(abs(table[0] - check), initial=0.) > 1e-12:
                    raise ArithmeticError("Automorphism average disagrees with the orbit compression")
            yield (op @ table.T).T


def square_lp(cuts, edges, density, degree=None, price=False):
    n = len(edges)
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 2)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        for param in (mosek.dparam.intpnt_tol_dfeas, mosek.dparam.intpnt_tol_pfeas,
                      mosek.dparam.intpnt_tol_rel_gap):
            task.putdouparam(param, 1e-11)
        task.appendvars(n + int(density is not None))
        task.putvarboundsliceconst(0, n, mosek.boundkey.lo, 0., 0.)
        if density is None:
            task.putclist(np.arange(n, dtype=np.int32), -edges)
            append_rows(task, np.ones((1, n)), np.ones(1), mosek.boundkey.fx)
            append_rows(task, cuts, np.zeros(len(cuts)), mosek.boundkey.lo)
        else:
            task.putvarbound(n, mosek.boundkey.up, 0., 1.)
            task.putcj(n, -1.)
            append_rows(task, np.array([np.r_[np.ones(n), 0.], np.r_[edges, 0.]]),
                        np.array([1., float(density)]), mosek.boundkey.fx)
            append_rows(task, np.column_stack((cuts, -np.ones(len(cuts)))),
                        np.zeros(len(cuts)), mosek.boundkey.lo)
        if degree is not None:
            row = degree if density is None else np.r_[degree, 0.]
            append_rows(task, row[None, :], np.zeros(1), mosek.boundkey.fx)
        stop = task.optimize()
        if task.getsolsta(mosek.soltype.itr) not in (mosek.solsta.optimal, mosek.solsta.unknown):
            raise ArithmeticError(f"Square margin LP failed: {stop}")
        x = np.asarray(task.getxx(mosek.soltype.itr))
        if price:
            if density is None or degree is None:
                raise ValueError("Catalogue pricing expects fixed density and degree")
            dual = np.asarray(task.gety(mosek.soltype.itr))
            if len(dual) != len(cuts) + 3 or min(dual[2:-1]) < -1e-7:
                raise ArithmeticError("Invalid multipliers for pricing the individual square rows")
    if not np.isfinite(x).all() or abs(x[:n].sum() - 1) > 1e-8:
        raise ArithmeticError("Square LP missed unit mass")
    if density is not None and abs(edges @ x[:n] - float(density)) > 1e-8:
        raise ArithmeticError("Square margin solve missed the density target")
    point = np.maximum(0., x[:n])
    if price:
        return point, x[-1], dual
    return point, float(edges @ x[:n]) if density is None else x[-1]


def raise_density(cuts, edge, baseline, degree=None):
    support = baseline > 0
    base = baseline[support]
    rows = cuts[:, support]
    rows = rows[rows.min(axis=1) < 0]
    rows /= abs(rows).max(axis=1)[:, None]
    proposal, attained = square_lp(rows, edge[support], None, degree[support] if degree is not None else None)
    proposal /= proposal.sum()
    original = rows @ base
    incoming = rows @ proposal
    violated = incoming < 0
    if np.any(original[violated] <= 0):
        raise ArithmeticError("The starting distribution lacks a positive margin on a violated square")
    # Retain a positive portion of each original rationally checkable margin.
    step = min(1., min(original[violated] / (original[violated]-incoming[violated]), default=1.))
    step *= .9999
    result = np.zeros_like(baseline)
    result[support] = (1-step)*base + step*proposal
    print(json.dumps(dict(pool_density=attained, mixed_step=float(step),
                          proposed_density=float(edge @ result))), flush=True)
    return result


def trim_masses(cuts, edge, mass, density, degree=None):
    # Tiny interior-point masses can sit on a face that forces them to zero.
    # Measure sign relative to the actual absolute expectation on the surviving support.
    absolute = abs(cuts)
    best = None
    for floor in np.r_[0., 10.**np.arange(-19, -6)]:
        trial = np.where(mass > floor, mass, 0.)
        trial /= trial.sum()
        if degree is not None:
            # Repair the same two largest unequal-degree atoms as in rational_masses.
            first = int(np.argmax(trial))
            second = int(np.argmax(np.where(degree != degree[first], trial, 0.)))
            if degree[first] == degree[second] or trial[second] == 0:
                continue
            delta = -(degree @ trial) / (degree[first] - degree[second])
            trial[first] += delta
            trial[second] -= delta
            if min(trial) < 0:
                continue
        if edge @ trial < float(density) - 1e-8:
            continue
        magnitude = absolute @ trial
        live = magnitude > 0
        relative = (cuts @ trial)[live] / magnitude[live]
        quality = (-int(np.sum(relative < -1e-12)), float(min(relative, default=1.)))
        if best is None or quality > best[0]:
            best = quality, trial, float(floor)
    if best is None:
        raise ArithmeticError("No trimmed candidate retains the search density")
    print(json.dumps(dict(support_floor=best[2], negative_relative_rows=-best[0][0],
                          minimum_relative=best[0][1])), flush=True)
    return best[1]


def price_square_hosts(model, cert, ids, density, rounds, output):
    """Admit omitted hosts with positive reduced cost from the stationary margin LP."""
    raw = np.vstack(list(square_rows(model, ids, cert)))
    for iteration in range(rounds+1):
        # Rows already nonnegative on the declared support need no constraint.
        active = raw.min(axis=1) < 0.
        scale = abs(raw[active]).max(axis=1)
        cuts = raw[active] / scale[:, None]
        edges, degree = model.edge[ids], model.station[ids]
        mass, local, dual = square_lp(cuts, edges, density, degree, price=True)
        trimmed = trim_masses(cuts, edges, mass, density, degree)
        atomic(output, rational_masses(model.hosts[ids], trimmed))
        point = cuts @ trimmed
        if min(point) >= -1e-12 or iteration == rounds:
            print(json.dumps(dict(iteration=iteration, declared_hosts=len(ids), minimum=float(min(point)),
                                  margin=float(local))), flush=True)
            break
        multipliers = np.maximum(0., dual[2:-1])
        coefficients = np.zeros(len(raw))
        coefficients[active] = multipliers / scale
        tables = model.zeros()
        start = 0
        for block in cert["blocks"]:
            n = len(block["terms"])
            terms = [(v, w) for (_, v), w in zip(block["terms"], coefficients[start:start+n], strict=True) if w]
            key = tuple(block[f] for f in ("s","l","root","second"))
            if terms:
                spec = model.blocks[key]
                model.place(tables, key, model.compress(spec, weighted_gram(terms)) * spec["norm"])
            start += n
        if start != len(raw):
            raise ArithmeticError("Incorrect number of individual square coefficients")
        score = model.scan(tables) + dual[0] + dual[1]*model.edge + dual[-1]*model.station
        local_scores = multipliers @ cuts + dual[0] + dual[1]*edges + dual[-1]*degree
        mismatch = max(abs(score[ids] - local_scores))
        if not np.isfinite(score).all() or mismatch > 1e-7:
            raise ArithmeticError(f"Full-catalogue square pricing mismatch {mismatch}")
        score[ids] = -np.inf
        add = np.argsort(score)[-128:]
        add = add[score[add] > max(1e-10, 10*mismatch)]
        print(json.dumps(dict(iteration=iteration, declared_hosts=len(ids), minimum=float(min(point)),
                              margin=float(local), catalogue_hosts=len(score), added=len(add),
                              largest_outside=float(score.max()), reconstruction_error=float(mismatch))), flush=True)
        if not len(add):
            break
        raw = np.column_stack((raw, np.vstack(list(square_rows(model, add, cert)))))
        ids = np.r_[ids, add]


def discover(cache, proof, support, witness, pool_size, density, output, batch_size, maximize, stationary_ablation=False, price_rounds=0):
    if pool_size < 1 or batch_size < 1:
        raise ValueError("Host and cut batch sizes must be positive")
    model = Seven(cache, False, stationarity=stationary_ablation)
    cert = json.loads(proof.read_bytes())
    if stationary_ablation:
        if not any(b["second"] for b in cert["blocks"]):
            raise ValueError("The root ablation requires an augmented source certificate")
        cert["blocks"] = [b for b in cert["blocks"] if not b["second"]]
    rows = json.loads(witness.read_bytes())
    masks = np.union1d(np.array(json.loads(support.read_bytes()), dtype=np.uint64),
                       np.array([h for h, _ in sorted(rows, key=lambda t: -Fraction(str(t[1])))[:pool_size]],
                                dtype=np.uint64))
    ids = np.searchsorted(model.hosts, masks)
    if max(ids) >= len(model.hosts) or not np.array_equal(model.hosts[ids], masks):
        raise ValueError("Unknown host representative")
    if price_rounds:
        if price_rounds < 0 or not stationary_ablation or maximize:
            raise ValueError("Host pricing uses the stationary ablation at fixed density")
        price_square_hosts(model, cert, ids, density, price_rounds, output)
        return
    cuts = np.vstack(list(square_rows(model, ids, cert)))
    if not np.isfinite(cuts).all():
        raise ArithmeticError("Nonfinite square coefficient")
    # If a square is nonpositive on every remaining host, its negative hosts
    # must have zero mass. Search only the face left after these reductions.
    while len(ids):
        nonpositive = cuts.max(axis=1) <= 0
        forbidden = np.any(cuts[nonpositive] < 0, axis=0)
        if not forbidden.any():
            break
        cuts, masks, ids = cuts[:, ~forbidden], masks[~forbidden], ids[~forbidden]
    if not len(ids) or not model.edge[ids].min() <= float(density) <= model.edge[ids].max():
        raise ValueError("The reduced host pool cannot attain the requested density")
    print(json.dumps(dict(remaining_hosts=len(ids), individual_squares=len(cuts))), flush=True)
    # A row with no negative entry is already feasible at every point in the simplex.
    cuts = cuts[cuts.min(axis=1) < 0]
    scale = np.max(abs(cuts), axis=1)
    cuts /= scale[:, None]
    edge = model.edge[ids]
    degree = model.station[ids] if stationary_ablation else None
    constraints = set()
    y = np.zeros(len(ids))
    y[np.argmax(edge)] = 1.
    for step in range(200):
        margins = cuts @ y
        ordered = np.argsort(margins)
        old = len(constraints)
        constraints.update(int(i) for i in ordered[:batch_size])
        if len(constraints) == old and step:
            break
        order = sorted(constraints)
        # The scalar is the minimum expectation among all potentially negative square rows.
        y, restricted = square_lp(cuts[order], edge, density, degree)
        margin = float(np.min(cuts @ y))
        print(json.dumps(dict(step=step, constraints=len(order), restricted=float(restricted),
                              minimum=margin, support=int(np.sum(y>0)))), flush=True)
        if margin > 1e-12 or restricted < -1e-9:
            break
    y = trim_masses(cuts, edge, y, density, degree)
    if maximize:
        y = raise_density(cuts, edge, y, degree)
    if stationary_ablation:
        atomic(output, rational_masses(masks, y))
        return
    masses = {int(h): Fraction(str(w)) for h, w in zip(masks, y, strict=True) if w > 0}
    mass = sum(masses.values())
    atomic(output, [[h, str(w / mass)] for h, w in sorted(masses.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "certificate", "hosts", "witness", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pool-size", type=int, default=300)
    parser.add_argument("--density", type=Fraction, default=Fraction("0.55754"))
    parser.add_argument("--batch-size", type=int, default=96, help="Maximum new square rows per solve.")
    parser.add_argument("--raise-density", action="store_true", help="Maximize density on the trimmed support before exact verification.")
    parser.add_argument("--ablate-root", action="store_true", help="Retain degree equality and all ordinary square factors of an augmented certificate.")
    parser.add_argument("--price-rounds", type=int, default=0, help="Price new hosts over the full catalogue for the root ablation.")
    args = parser.parse_args()
    discover(args.cache, args.certificate, args.hosts, args.witness, args.pool_size, args.density, args.output, args.batch_size, args.raise_density, args.ablate_root, args.price_rounds)
