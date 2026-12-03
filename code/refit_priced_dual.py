"""Refit retained dual weights at a fixed rational working-LP witness."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import mosek
import numpy as np
from scipy.optimize import minimize_scalar

from audit_working_master import sha
from compare import read_proof
from refine_priced_witness import append_rows
from search import Directions, Incumbent, Seven, atomic, block_pairing_rows


def measure(scores, density, pairings, degree_contribution=0.):
    upper = float(scores.max() - density)
    return dict(density_gap=abs(upper), average_host_slack=abs(upper - pairings.sum() - degree_contribution),
                sum_absolute_block_pairings=float(np.abs(pairings).sum()))


def step(weights, station, scores, columns, station_row, rows, trace, cap, density, radius,
         degree_moment=0., aggregate_station=0.):
    # Each variable changes an existing column weight, the extra degree multiplier,
    # the upper bound (relative to the known density), or a block-pairing epigraph.
    m, n = rows.shape
    unit = 1e-6
    norm = np.maximum(np.abs(columns).max(axis=0), trace / cap)
    width = radius*np.maximum(weights, .001/np.maximum(norm, 1e-15))
    station_width = radius * max(1., abs(station) / 4)
    upper_index, error_index = n+1, n+2
    first_abs = n+3
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 3)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        for key in (mosek.dparam.intpnt_tol_pfeas, mosek.dparam.intpnt_tol_dfeas, mosek.dparam.intpnt_tol_rel_gap):
            task.putdouparam(key, 1e-11)
        task.appendvars(first_abs + m)
        task.putvarboundslice(0, n, [mosek.boundkey.ra]*n, -np.minimum(1., weights/width), np.ones(n))
        task.putvarbound(n, mosek.boundkey.ra, -1., 1.)
        task.putvarbound(upper_index, mosek.boundkey.fr, 0., 0.)
        task.putvarboundsliceconst(error_index, first_abs+m, mosek.boundkey.lo, 0., 0.)
        task.putcj(error_index, 1.)
        indices = np.arange(n+1, dtype=np.int32)
        task.putqobj(indices, indices, np.full(n+1, .002/(n+1)))

        def upper(matrix, rhs):
            scale = np.maximum(np.abs(matrix).max(axis=1), np.maximum(abs(rhs), 1e-12))
            append_rows(task, matrix / scale[:, None], rhs / scale, mosek.boundkey.up)

        # Score <= density + unit*u on every selected host.
        upper(np.column_stack((columns*width, station_row*station_width, np.full(len(scores), -unit))),
              density - scores)
        upper((trace*width)[None, :], np.array([cap-trace@weights]))
        signed = np.vstack((rows, -rows))
        lhs = np.zeros((2*m, first_abs+m))
        lhs[:, :n] = signed * width
        lhs[:, first_abs:] = -unit * np.tile(np.eye(m), (2, 1))
        upper(lhs, -(signed @ weights))
        # |u| <= t, sum of absolute block pairings <= unit*t, and mean host slack <= unit*t.
        checks = np.zeros((4, first_abs+m))
        checks[:, error_index] = -unit
        checks[0, upper_index], checks[1, upper_index] = unit, -unit
        checks[2, first_abs:] = unit
        checks[3, upper_index] = unit
        checks[3, :n] = -rows.sum(axis=0) * width
        checks[3, n-1] -= degree_moment * aggregate_station * width[-1]
        checks[3, n] = -degree_moment * station_width
        mean_degree = degree_moment * (station + weights[-1]*aggregate_station)
        upper(checks, np.r_[np.zeros(3), (rows @ weights).sum()+mean_degree])
        code = task.optimize()
        if task.getsolsta(mosek.soltype.itr) not in (mosek.solsta.optimal, mosek.solsta.unknown):
            raise ArithmeticError(f"Retained dual refit failed: {code}")
        x = np.array(task.getxx(mosek.soltype.itr))
        if not np.all(np.isfinite(x)):
            raise ArithmeticError("Nonfinite retained dual step")
        new = np.maximum(0., weights + width*x[:n])
        if trace @ new > cap:
            new *= cap/(trace @ new)
        return new, station + station_width*x[n], x[error_index]*unit


def refit(cache, checkpoint, proof, out, rounds):
    cert = read_proof(proof)
    recipe = json.loads((proof / "recipe.json").read_bytes())
    state = json.loads((checkpoint / "state.json").read_bytes())
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    distribution = proof / "distribution.json"
    recovered = json.loads((proof / "rational-audit.json").read_bytes())
    columns_proof = json.loads((proof / "column-audit.json").read_bytes())
    if (sha(checkpoint / "state.json") != capture["state_sha256"] or capture["state_sha256"] != recipe["state_sha256"]
            or state["origin"]["initial_host_masks"] != [0] or state["origin"]["initial_directions"] != 0
            or not state["origin"].get("stationarity", True) or recovered["certificate_sha256"] != cert["sha256"]
            or sha(distribution) != recovered["distribution_sha256"] or not recovered["within_tolerance"]
            or not columns_proof["within_tolerance"] or columns_proof["distribution_sha256"] != sha(distribution)
            or columns_proof["state_sha256"] != capture["state_sha256"]):
        raise ValueError("Expected a verified native witness bound to the captured cold model")
    degree_moment = float(Fraction(columns_proof["stationarity"]))
    model = Seven(cache, state["origin"]["perturb"])
    dirs = Directions(model, state.pop("directions"))
    ref = state["incumbent_checkpoint"]
    incumbent_path = checkpoint / f".incumbent-{ref['slot']}.json"
    if sha(incumbent_path) != capture["incumbent_sha256"]:
        raise ValueError("Incumbent does not match its checkpoint")
    prior = Incumbent(model, incumbent_path)
    aggregate = prior.scores - model.edge
    saved = json.loads(distribution.read_bytes())
    masks = np.asarray([h for h, _ in saved], dtype=np.uint64)
    ids = np.searchsorted(model.hosts, masks)
    exact = [Fraction(w) for _, w in saved]
    if (sum(exact) != 1 or min(exact) < 0 or np.any(ids >= len(model.hosts))
            or len(np.unique(ids)) != len(ids) or not np.array_equal(model.hosts[ids], masks)):
        raise ValueError("Invalid witness probability or support")
    mass = np.asarray(list(map(float, exact)))
    density = float(Fraction(recovered["density"]))
    operators = model.operators(ids)
    groups = list(model.blocks)
    rows = np.zeros((len(groups), len(dirs.dirs)+1))
    previous = block_pairing_rows(model, prior, ids, operators) @ mass
    for block, mean in zip(dict.fromkeys(k for k, _ in prior.terms), previous, strict=True):
        rows[groups.index(block), -1] = mean
    for i, block in enumerate(groups):
        if block in dirs.groups:
            rows[i, dirs.groups[block]] = (operators[block].T @ mass) @ dirs.tables[block]
    del operators
    weights = np.zeros(rows.shape[1])
    weights[recipe["selected_indices"]] = recipe["weights"][1:]
    weights[-1] = recipe["weights"][0]
    station = recipe["extra_stationarity"]
    trace, cap = np.r_[dirs.traces, prior.trace], state["trace_limit"]

    def full(w, degree):
        return model.edge + model.station * degree + model.scan(dirs.weighted(w[:-1])) + w[-1]*aggregate

    scores = full(weights, station)
    means = rows @ weights
    degree_mean = degree_moment * (station + weights[-1]*prior.station)
    if abs(float(scores.max())-recipe["actual_maximum"]) > 1e-9 or abs((scores[ids]@mass-density)-means.sum()-degree_mean) > 2e-11:
        raise ArithmeticError("Source scores do not reconstruct on the fixed witness")
    original = json.loads((proof / "complementarity-audit.json").read_bytes())
    key = "sum_absolute_block_pairings"
    if abs(float(Fraction(original["scalar_residuals"][key])) - abs(means).sum()) > 4e-11:
        raise ArithmeticError("Source Gram pairings disagree with integer audit")
    out.mkdir()
    atomic(out / "inputs.json", dict(state_sha256=capture["state_sha256"], certificate_sha256=cert["sha256"],
                                     distribution_sha256=sha(distribution), source_recipe_sha256=sha(proof/"recipe.json")))
    # Price global host inequalities. Preserve the feasible prefix when a new endpoint violates unpriced rows.
    active = np.unique(np.r_[np.argpartition(scores, -650)[-650:], ids[np.argsort(mass)[-150:]]])
    best = max(measure(scores, density, means, degree_mean).values())
    radius = .4
    for iteration in range(rounds):
        host_columns = np.column_stack((dirs.columns(model.operators(active)), aggregate[active]))
        trial, degree, predicted = step(weights, station, scores[active], host_columns, model.station[active],
                                        rows, trace, cap, density, radius, degree_moment, prior.station)
        endpoint = full(trial, degree)
        trial_means = rows @ trial
        trial_degree_mean = degree_moment * (degree + trial[-1]*prior.station)
        if abs((endpoint[ids]@mass-density)-trial_means.sum()-trial_degree_mean) > 4e-11:
            raise ArithmeticError("Proposed pairings do not reconstruct the expected score")
        delta, change = endpoint-scores, trial_means-means
        def error(t):
            return max(measure(scores+t*delta, density, means+t*change,
                               degree_mean+t*(trial_degree_mean-degree_mean)).values())
        line = minimize_scalar(error, bounds=(0., 1.), method="bounded", options={"xatol": 1e-13})
        gain, t = min((error(t), t) for t in (0., 1., line.x))
        if gain < best:
            weights += t*(trial-weights)
            station += t*(degree-station)
            scores += t*delta
            means += t*change
            degree_mean += t*(trial_degree_mean-degree_mean)
            best = gain
            keep = np.flatnonzero(weights[:-1] > 0)
            atomic(out/"recipe.json", dict(state_sha256=capture["state_sha256"], selected_indices=keep.tolist(),
                   weights=np.r_[weights[-1], weights[keep]].tolist(), extra_stationarity=station,
                   actual_maximum=float(scores.max()), dual_upper=float(scores.max()), working_objective=density,
                   distribution_sha256=sha(distribution)))
        record = dict(iteration=iteration, hosts=len(active), full_error=best, restricted_prediction=predicted,
                      endpoint_error=max(measure(endpoint, density, trial_means, trial_degree_mean).values()), step=t,
                      residuals=measure(scores, density, means, degree_mean))
        print(json.dumps(record), flush=True)
        with (out/"iterations.jsonl").open("a") as stream:
            print(json.dumps(record), file=stream)
        if best < 8e-8:
            break
        high = np.argpartition(endpoint, -180)[-180:]
        moving = np.flatnonzero(delta > 1e-14)
        crossing = (max(scores.max(), density)+1e-10-scores[moving])/delta[moving]
        first = moving[np.argsort(crossing)[:120]]
        active = np.union1d(active, np.r_[high, first])
        radius = max(.03, radius*.8) if t < 1e-5 else min(1., radius*1.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "checkpoint", "proof", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rounds", type=int, default=30)
    a = parser.parse_args()
    if a.rounds < 1 or a.output.exists():
        parser.error("Use a positive budget and a fresh output directory")
    refit(a.cache, a.checkpoint, a.proof, a.output, a.rounds)
