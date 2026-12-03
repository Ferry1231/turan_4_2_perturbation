"""Resolve a cold-run working master and price additional hosts for its retained cuts."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from audit_working_master import sha
from compact_gram import best_step
from search import Directions, Seven, atomic, master, save_distribution


def refit_upper(model, dirs, previous, trace, declared, capture, proof, out, steps):
    from compare import read_proof
    from spectral_exchange import additional_hosts, box_master

    verified = read_proof(proof)
    recipe = json.loads((proof / "recipe.json").read_bytes())
    if (recipe["state_sha256"] != capture["state_sha256"]
            or json.loads((proof / "capture.json").read_bytes()) != capture
            or json.loads((proof / "declared-hosts.json").read_bytes()) != model.hosts[declared].tolist()):
        raise ValueError("The refit must use its own verified pricing state and declared host set")
    # Variables are the extra degree multiplier, retained directions and the aggregate.
    weights = np.zeros(len(trace) + 1)
    weights[0] = recipe["extra_stationarity"]
    weights[-1] = recipe["weights"][0]
    weights[1 + np.asarray(recipe["selected_indices"], dtype=int)] = recipe["weights"][1:]
    trace = np.r_[0.0, trace]
    aggregate = previous - model.edge

    def correction(w):
        return w[0] * model.station + w[-1] * aggregate + model.scan(dirs.weighted(w[1:-1]))

    scores = model.edge + correction(weights)
    if abs(scores.max() - recipe["actual_maximum"]) > 2e-11 or trace @ weights > 1 + 1e-12:
        raise ArithmeticError("The refit source fails the full score or trace check")
    active = np.argpartition(scores, -512)[-512:]
    # Cutting-plane LP subproblems need only the current near-maximizers.
    # Every accepted step is measured on the full catalogue.
    radius = .005
    atomic(out / "refit-inputs.json", dict(state_sha256=capture["state_sha256"],
           certificate_sha256=verified["sha256"], source_recipe_sha256=sha(proof/"recipe.json")))
    atomic(out / "recipe.json", recipe)
    atomic(out / "declared-hosts.json", model.hosts[declared].tolist())
    for step in range(steps):
        maximum = float(scores.max())
        columns = np.column_stack((model.station[active], dirs.columns(model.operators(active)), aggregate[active]))
        norm = np.maximum(np.max(abs(columns), axis=0), np.maximum(trace, 1e-12))
        widths = radius * np.maximum(abs(weights), .01 / norm)
        widths[0] = radius * max(1., abs(weights[0]))
        if not model.use_stationarity:
            widths[0] = 0.
        slack = maximum - scores[active]
        delta, predicted, _ = box_master(columns, weights, widths, slack, trace)
        solver = "interior"
        if (columns @ delta - slack).max() >= 0:
            delta, predicted, _ = box_master(columns, weights, widths, slack, trace, simplex=True)
            solver = "dual-simplex"
        trial = weights + delta
        trial[1:] = np.maximum(0., trial[1:])
        if not model.use_stationarity:
            trial[0] = 0.
        if trace @ trial > 1.:
            trial[1:] /= trace @ trial
        delta = trial - weights
        restricted = float((columns @ delta - slack).max())
        if restricted > 0:
            delta.fill(0.)
            restricted = float(-slack.min())
            solver += "-zero-step"
        change = correction(delta)
        endpoint = scores + change
        fraction = best_step(scores, change, 42)
        new = weights + fraction * delta
        if fraction:
            new[1:] = np.maximum(0., new[1:])
            physical = model.edge + correction(new)
            discrepancy = np.max(abs(physical - (scores + fraction * change)))
            if discrepancy > 2e-11:
                raise ArithmeticError("Incremental and direct full-catalogue scores disagree")
        accepted = bool(fraction and physical.max() < maximum and trace @ new <= 1 + 1e-13)
        next_hosts = additional_hosts(endpoint, scores, change)
        if accepted:
            scores, weights = physical, new
            keep = np.flatnonzero(weights[1:-1] > 0.)
            atomic(out / "recipe.json", dict(
                state_sha256=capture["state_sha256"], selected_indices=keep.tolist(),
                weights=np.r_[weights[-1], weights[1 + keep]].tolist(), extra_stationarity=weights[0],
                actual_maximum=float(scores.max()), dual_upper=float(scores.max()),
                working_objective=recipe["working_objective"], refit_step=step,
            ))
        print(json.dumps(dict(step=step, active_hosts=len(active), source_maximum=maximum,
                              solver=solver, predicted_change=predicted, measured_restricted_change=restricted, endpoint_maximum=float(endpoint.max()),
                              fraction=fraction, accepted=accepted, maximum=float(scores.max()), radius=radius)), flush=True)
        expanded = np.union1d(active, next_hosts)
        if fraction < .05:
            radius = max(1e-7, radius * .25)
        active = expanded


def solve(cache, checkpoint, declared, out, steps, gap_tolerance=6e-8, refit_proof=None):
    if not np.isfinite(gap_tolerance) or gap_tolerance <= 0:
        raise ValueError("Expected a positive finite pricing tolerance")
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    if sha(checkpoint / "state.json") != capture["state_sha256"]:
        raise ValueError("Working state hash mismatch")
    state = json.loads((checkpoint / "state.json").read_bytes())
    origin = state["origin"]
    if origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0:
        raise ValueError("Expected an empty-host cold-start trajectory")
    ref = state["incumbent_checkpoint"]
    if state["iteration"] != capture["round"] or ref["slot"] != capture["slot"]:
        raise ValueError("The saved state and its capture disagree")
    perturb = origin["perturb"]
    if not perturb:
        extra = state.get("added_perturbation_indices", [])
        if "added_perturbation_index" in state:
            index = state["added_perturbation_index"]
            if extra or index != capture.get("added_perturbation_index") or index != capture.get("added_index"):
                raise ValueError("Invalid separated square index")
            extra = [index]
        elif extra != capture.get("added_perturbation_indices", []):
            raise ValueError("The four-root control differs from its capture")
        if extra != [i for i, (key, _) in enumerate(state["directions"]) if key[-1]]:
            raise ValueError("The ordinary dictionary contains unaccounted four-root columns")
        perturb = bool(extra)
    model = Seven(cache, perturb, stationarity=origin.get("stationarity", True))
    dirs = Directions(model, state.pop("directions"))
    previous = np.load(checkpoint / f".scores-{ref['slot']}.npy")
    if previous.max() != capture["maximum"] or ref["maximum"] != capture["maximum"]:
        raise ValueError("Invalid committed host scores")
    masks = np.asarray(json.loads(declared.read_bytes()), dtype=np.uint64)
    ids = np.searchsorted(model.hosts, masks)
    if (np.any(ids >= len(model.hosts)) or not np.array_equal(np.unique(ids), ids)
            or not np.array_equal(model.hosts[ids], masks) or not np.all(np.isin(state["ids"], ids))):
        raise ValueError("Expected sorted legal hosts containing every committed row")
    tr = np.r_[dirs.traces, ref["trace"]] / state["trace_limit"]
    if refit_proof is not None:
        refit_upper(model, dirs, previous, tr, ids, capture, refit_proof, out, steps)
        return
    theta = np.zeros(len(tr))
    theta[-1] = 1.0
    station, best = 0.0, np.inf
    scores = previous.copy()
    for step in range(steps):
        ops = model.operators(ids)
        columns = np.column_stack((dirs.columns(ops), previous[ids] - model.edge[ids]))
        y, dual, error, basis = master(
            model.edge[ids], model.station[ids], columns, ids, None,
            state["iteration"] + 1, trace_row=tr, objective_center=ref["maximum"],
        )
        if not model.use_stationarity:
            dual[1] = 0.0
        objective = float(-dual[0])
        w = np.maximum(0.0, dual[2:])
        trial = (model.edge + dual[1] * model.station + model.scan(dirs.weighted(w[:-1]))
                 + w[-1] * (previous - model.edge))
        change = trial - scores
        fraction = best_step(scores, change, 40)
        weights = (1 - fraction) * theta + fraction * w
        if fraction and tr @ weights <= 1 + 1e-11:
            theta = weights
            station = (1 - fraction) * station + fraction * dual[1]
            scores += fraction * change
        maximum = float(scores.max())
        gap = abs(maximum - objective)
        print(json.dumps(dict(step=step, hosts=len(ids), objective=objective,
                              catalogue_maximum=maximum, lp_residual=error, gap=gap)), flush=True)
        if gap < best:
            best = gap
            active = np.flatnonzero(theta[:-1] > 0)
            atomic(out / "recipe.json", dict(
                state_sha256=capture["state_sha256"], z=basis["auxiliary_slack"],
                selected_indices=active.tolist(), weights=np.r_[theta[-1], theta[active]].tolist(),
                extra_stationarity=station, actual_maximum=maximum, dual_upper=maximum,
                working_objective=objective, objective_gap=gap, linear_error=error, step=step,
            ))
            save_distribution(out / "working-distribution.json", model.hosts, ids, y)
            atomic(out / "declared-hosts.json", model.hosts[ids].tolist())
        if gap < gap_tolerance:
            break
        worst = np.argpartition(trial, -192)[-192:]
        slopes = trial - scores
        positive = np.flatnonzero(slopes > 1e-12)
        crossings = (maximum + 1e-10 - scores[positive]) / slopes[positive]
        first = positive[np.argsort(crossings)[:96]]
        extended = np.union1d(ids, np.r_[worst, first])
        if len(extended) == len(ids):
            break
        ids = extended


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "checkpoint", "declared", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--refit-proof", type=Path, help="Polish this state's certified dual on the full catalogue using only its retained directions.")
    parser.add_argument("--gap-tolerance", type=float, default=6e-8, help="Stop pricing when the full-catalogue maximum agrees with the working objective to this absolute tolerance.")
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists():
        parser.error("Use a positive step count and a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir()
        solve(args.cache, args.checkpoint, args.declared, result, args.steps, args.gap_tolerance, args.refit_proof)
        result.rename(args.output)
