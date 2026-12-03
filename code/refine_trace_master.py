"""Recover a feasible lower objective for one declared, trace-capped working LP."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import mosek
import numpy as np
from scipy.linalg import qr

from align_working_density import align_anchors
from audit_working_master import sha
from refine_priced_witness import append_rows, read_mass
from search import Directions, Seven, atomic


def load_master(cache, checkpoint, pricing):
    state = json.loads((checkpoint / "state.json").read_bytes())
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    recipe = json.loads((pricing / "recipe.json").read_bytes())
    origin = state["origin"]
    ref = state["incumbent_checkpoint"]
    if (sha(checkpoint / "state.json") != capture["state_sha256"] or
            capture["state_sha256"] != recipe["state_sha256"] or capture["slot"] != ref["slot"]
            or origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0
            or not origin.get("stationarity", True)):
        raise ValueError("Expected the captured degree-stationary cold model of the priced LP")
    model = Seven(cache, origin["perturb"])
    masks = np.array(json.loads((pricing / "declared-hosts.json").read_bytes()), dtype=np.uint64)
    ids = np.searchsorted(model.hosts, masks)
    if (np.any(ids >= len(model.hosts)) or not np.array_equal(masks, model.hosts[ids])
            or not np.array_equal(np.unique(masks), masks) or not np.isin(state["ids"], ids).all()):
        raise ValueError("Invalid declared host set")
    directions = Directions(model, state.pop("directions"))
    previous = np.load(checkpoint / f".scores-{ref['slot']}.npy", mmap_mode="r")
    if previous.max() != ref["maximum"] or ref["maximum"] != capture["maximum"]:
        raise ValueError("Inconsistent incumbent scores")
    columns = np.column_stack((directions.columns(model.operators(ids)), previous[ids] - model.edge[ids])).T
    trace = np.r_[directions.traces, ref["trace"]] / state["trace_limit"]
    if not np.all(trace > 0):
        raise ValueError("This recovery routine expects positive trace for every retained column")
    objective = Fraction(str(recipe["working_objective"]))
    moments = np.vstack((np.ones(len(ids)), model.station[ids], model.edge[ids] - float(objective)))
    return masks, np.ascontiguousarray(columns), trace, moments, objective


def step(columns, trace, moments, center, indices, anchors, inverse, eliminate, unbounded_trace=False,
         density_excess=None):
    # Changes in edge density and in the trace slack are measured in units of q.
    # Three anchor weights impose exact affine equalities in the rational export.
    q, width = 1e-7, 5e-6
    anchored = columns[:, anchors]
    free = (columns[:, indices] - anchored @ eliminate[:, indices]) * width
    shift = (anchored @ inverse[:, 2]) * q
    mean = columns @ center
    scale = np.maximum.reduce([np.max(abs(free), axis=1), abs(mean), abs(shift), q*trace,
                               np.full(len(trace), 1e-20)])
    design = np.column_stack((free / scale[:, None], shift / scale, q*trace / scale))
    margin = np.minimum(1e-15*np.max(abs(columns), axis=1), 1e-11*trace)
    if unbounded_trace:
        # Seek a margin for exact rounding without any slack in the column inequalities.
        margin = np.minimum(1e-10*np.max(abs(columns), axis=1), 5e-10*trace)
    anchors_design = np.column_stack((-eliminate[:, indices]*width, inverse[:, 2]*q, np.zeros(3)))
    anchor_scale = np.max(abs(anchors_design), axis=1)
    n = len(indices)
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 3)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        for key in (mosek.dparam.intpnt_tol_pfeas, mosek.dparam.intpnt_tol_dfeas, mosek.dparam.intpnt_tol_rel_gap):
            task.putdouparam(key, 1e-11)
        task.appendvars(n+2)
        task.putvarboundslice(0, n, [mosek.boundkey.ra]*n, np.maximum(-1e4, -center[indices]/width), np.full(n, 1e4))
        task.putvarbound(n, mosek.boundkey.ra, -40., 40.)
        if unbounded_trace:
            task.putvarbound(n+1, mosek.boundkey.fx, 0., 0.)
        else:
            task.putvarbound(n+1, mosek.boundkey.ra, 0., 40.)
        task.putcj(n, -1.)
        task.putcj(n+1, 1.)
        if density_excess is not None:
            # At the specified density, minimize the signed trace slack. A
            # negative optimum leaves a positive margin in every retained cut.
            fixed = (density_excess - moments[2] @ center) / q
            task.putvarbound(n, mosek.boundkey.fx, fixed, fixed)
            task.putvarbound(n+1, mosek.boundkey.fr, 0., 0.)
            task.putcj(n, 0.)
        append_rows(task, design, (margin-mean)/scale, mosek.boundkey.lo)
        append_rows(task, anchors_design/anchor_scale[:, None], -center[anchors]/anchor_scale, mosek.boundkey.lo)
        code = task.optimize()
        status = task.getsolsta(mosek.soltype.itr)
        if unbounded_trace and density_excess is None and status == mosek.solsta.prim_infeas_cer:
            # A restricted host set need not contain a strictly feasible point.
            # Price new hosts using a penalized auxiliary, then check the trial
            # against the original columns without that auxiliary.
            task.putvarbound(n+1, mosek.boundkey.ra, 0., 40.)
            task.putcj(n+1, 1e4)
            code = task.optimize()
            status = task.getsolsta(mosek.soltype.itr)
        if status not in (mosek.solsta.optimal, mosek.solsta.unknown):
            raise ArithmeticError(f"No primal trial point: {code}, {status}")
        x = np.array(task.getxx(mosek.soltype.itr))
        multipliers = np.array(task.gety(mosek.soltype.itr))[:len(trace)] / scale
    trial = center.copy()
    change = x[:n]*width
    trial[indices] += change
    trial[anchors] += inverse[:, 2]*x[n]*q - eliminate[:, indices] @ change
    trial = np.maximum(trial, 0.)
    density_change = moments[2] @ center + x[n]*q
    trial[anchors] += inverse @ (np.array([1., 0., density_change]) - moments @ trial)
    if not np.isfinite(trial).all() or trial.min() < 0:
        raise ArithmeticError("Failed nonnegative affine correction of the proposed witness")
    slack = max(0., np.max(-(columns @ trial) / trace))
    gradient = multipliers @ columns
    return trial, float(density_change), float(slack), gradient - gradient[anchors] @ eliminate


def recover(cache, checkpoint, pricing, out, rounds, unbounded_trace=False, margin_density=None,
            optimality_gap=8.5e-8, seed=None):
    if margin_density is not None and not 0 < margin_density < 1:
        raise ValueError("Expected a fixed margin-search density in (0,1)")
    masks, columns, trace, moments, objective = load_master(cache, checkpoint, pricing)
    if not np.isfinite(optimality_gap) or optimality_gap <= 0:
        raise ValueError("Expected a finite positive stopping gap")
    if seed is not None:
        enclosure = json.loads((seed.parent / "enclosure.json").read_bytes())
        if (enclosure["distribution_sha256"] != sha(seed) or
                enclosure["declared_sha256"] != sha(pricing / "declared-hosts.json") or
                enclosure["state_sha256"] != sha(checkpoint / "state.json")):
            raise ValueError("The recovery seed is not bound to this cold working model")

    native = read_mass(seed if seed is not None else pricing / "working-distribution.json", masks)
    pool = np.argsort(native)[-128:]
    normalized = moments[:, pool] / np.maximum(1e-12, abs(moments[:, pool]).max(axis=1))[:, None]
    _, _, pivot = qr(normalized, mode="economic", pivoting=True)
    anchors = pool[pivot[:3]]
    inverse = np.linalg.inv(moments[:, anchors])
    eliminate = inverse @ moments
    center = native.copy()
    start_density = moments[2] @ center if seed is not None else 0.
    center[anchors] += inverse @ (np.array([1., 0., start_density]) - moments @ center)
    if min(center) < 0:
        raise ValueError("Insufficient mass on the anchors for this working LP")
    active = set(np.flatnonzero(native > 1e-10))
    active.difference_update(anchors)
    best = (True, np.inf, np.inf)
    out.mkdir()
    seed_at_requested_density = seed is not None and (margin_density is None or Fraction(enclosure["density"]) == margin_density)
    if seed_at_requested_density:
        seed_slack = float(Fraction(enclosure["trace_slack"]))
        seed_gap = float(objective - Fraction(enclosure["finite_optimum_lower"]))
        infeasible = unbounded_trace and seed_slack > 0
        best = (infeasible, seed_slack if infeasible else 0., seed_gap)
        (out / "distribution.json").write_bytes(seed.read_bytes())
        atomic(out / "best.json", dict(seed_sha256=sha(seed), estimated_objective_gap=seed_gap,
                                       trace_slack=seed_slack))
    for iteration in range(rounds):
        indices = np.array(sorted(active))
        trial, excess, slack, gain = step(columns, trace, moments, center, indices, anchors, inverse, eliminate,
                                          unbounded_trace=unbounded_trace,
                                          density_excess=float(margin_density-objective) if margin_density is not None else None)
        gap = slack-excess
        record = dict(iteration=iteration, adjustable_hosts=len(indices), density_excess=excess,
                      trace_slack=slack, estimated_objective_gap=gap)
        with (out / "iterations.jsonl").open("a") as journal:
            print(json.dumps(record), file=journal)
        print(json.dumps(record), flush=True)
        infeasible = unbounded_trace and slack > 0
        merit = (infeasible, slack if infeasible else 0., gap)
        if merit < best:
            best, center = merit, trial
            atomic(out / "raw.json", [(int(h), str(w)) for h, w in zip(masks, trial) if w])
            target = margin_density if margin_density is not None else objective + Fraction(str(excess))
            atomic(out / "target.json", dict(working_objective=str(target)))
            anchor_masks = masks[anchors].tolist()
            rows = align_anchors(out / "raw.json", out / "target.json", anchor_masks)
            atomic(out / "distribution.json", rows)
            atomic(out / "best.json", dict(record, anchor_masks=anchor_masks))
        remaining = np.setdiff1d(np.arange(len(masks)), np.r_[indices, anchors])
        fixed_density_reached = margin_density is not None and slack == 0
        if (not best[0] and (fixed_density_reached or best[2] < optimality_gap)) or not len(remaining):
            break
        active.update(remaining[np.argsort(gain[remaining])[-800:]])
    if unbounded_trace and best[0]:
        raise ArithmeticError("The best trial still needs positive trace slack; an uncapped witness was not recovered.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "checkpoint", "pricing", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--optimality-gap", type=float, default=8.5e-8,
                        help="Continue host pricing until the recovered lower objective reaches this numerical distance from the working objective.")
    parser.add_argument("--seed", type=Path, help="Start recovery from a previously checked law on these declared hosts.")
    parser.add_argument("--unbounded-trace", action="store_true", help="Require nonnegative expectation in every retained column without trace slack.")
    parser.add_argument("--margin-density", type=Fraction,
                        help="Fix this exact density and maximize the smallest trace-normalized retained-column expectation.")
    args = parser.parse_args()
    if args.rounds < 1 or args.output.exists():
        parser.error("Use a positive round budget and a new output directory")
    recover(args.model, args.checkpoint, args.pricing, args.output, args.rounds, args.unbounded_trace, args.margin_density,
            args.optimality_gap, args.seed)
