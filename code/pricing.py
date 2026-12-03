"""Full-catalog host pricing, exchange checkpoint installation, and working-dual export."""

import argparse
from collections import defaultdict
import errno
from fractions import Fraction
import hashlib
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from tempfile import TemporaryDirectory

import numpy as np

from certify import read_proof
from exchange import best_step
from search import (
    AUXILIARY,
    Directions,
    Incumbent,
    Seven,
    atomic,
    block_pairing_rows,
    master,
    save_distribution,
    terminal_error,
)

def sha(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def retained_certificate(model, dirs, source, path, state_hash, witness_hash):
    recipe = json.loads(path.read_bytes())
    if (
        recipe["state_sha256"] != state_hash
        or recipe["distribution_sha256"] != witness_hash
    ):
        raise ValueError("The proposed dual must name the saved state and witness")
    indices = recipe["selected_indices"]
    if any(type(i) is not int or not 0 <= i < len(dirs.dirs) for i in indices):
        raise ValueError("Working column index outside the saved state")
    if len(set(indices)) != len(indices):
        raise ValueError("Invalid or repeated working column index")
    coefficients = np.asarray(recipe["weights"], dtype=float)
    if (
        coefficients.shape != (1 + len(indices),)
        or not np.isfinite(coefficients).all()
        or np.any(coefficients < 0)
    ):
        raise ValueError("Expected finite, nonnegative incumbent and column weights")
    station = float(recipe["extra_stationarity"])
    if not model.use_stationarity and Fraction(str(recipe["extra_stationarity"])) != 0:
        raise ValueError("Station-free working dual contains a degree multiplier")
    upper = float(recipe["dual_upper"])
    if not np.isfinite([station, upper]).all():
        raise ValueError("The proposed objective and degree multiplier must be finite")
    weights = np.zeros(len(dirs.dirs))
    weights[indices] = coefficients[1:]
    values = (
        model.edge + coefficients[0] * (source.scores - model.edge)
        + station * model.station + model.scan(dirs.weighted(weights))
    )
    terms = {key: coefficients[0] * w for key, w in source.terms.items() if coefficients[0] * w}
    for block, vector, weight in dirs.expanded(weights):
        key = block, tuple(vector)
        terms[key] = terms.get(key, 0.) + weight
    source.terms = terms
    source.station = coefficients[0] * source.station + station
    source.trace = float(coefficients[0] * source.trace + weights @ dirs.traces)
    source.scores = values
    return upper


def audit(
    cache, state_file, candidate, distribution, trace_slack, extend, tolerance,
    retained_dual=None, declared_hosts=None, selected_incumbent=None,
):
    if trace_slack < 0 or not np.isfinite(trace_slack) or not 0 < tolerance <= 1e-7:
        raise ValueError(
            "Expected nonnegative finite trace slack and a tolerance at most 1e-7"
        )
    capture = json.loads((state_file.parent / "capture.json").read_bytes())
    if (
        sha(state_file) != capture["state_sha256"]
        or sha(candidate) != capture["incumbent_sha256"]
    ):
        raise ValueError("Inputs do not match the committed state and incumbent hashes")
    state = json.loads(state_file.read_bytes())
    origin = state["origin"]
    if (
        origin["initial_host_masks"] != [0]
        or origin["initial_directions"] != 0
        or tuple(origin["aux"]) != AUXILIARY
        or capture["round"] != state["iteration"]
    ):
        raise ValueError("Inconsistent cold-start checkpoint")
    ref = state["incumbent_checkpoint"]
    if capture["slot"] != ref["slot"] or capture["maximum"] != ref["maximum"]:
        raise ValueError("Incumbent slot and objective do not match the source record")
    model = Seven(cache, origin["perturb"], stationarity=origin.get("stationarity", True))
    incumbent = Incumbent(model, candidate)
    rebuilt_scores, rebuilt_trace = incumbent.scores, incumbent.trace
    score_file = state_file.parent / f".scores-{ref['slot']}.npy"
    score_hash = sha(score_file)
    if "scores_sha256" in capture and capture["scores_sha256"] != score_hash:
        raise ValueError("Committed incumbent score file has a different hash")
    scores = np.load(score_file, allow_pickle=False)
    trace = ref["trace"]
    if (
        scores.shape != model.edge.shape
        or scores.dtype != np.float64
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid committed host score array")
    target = float(scores.max())
    reconstruction_error = float(np.max(abs(scores - rebuilt_scores)))
    if (
        target != ref["maximum"]
        or reconstruction_error > 1e-9
        or abs(trace - rebuilt_trace) > 1e-10 * max(trace, 1)
    ):
        raise ArithmeticError(
            "The full-catalog scan fails to reconstruct the committed incumbent"
        )
    dirs = Directions(model, state.pop("directions"))
    trace_limit = state["trace_limit"]
    if trace_limit <= 0:
        raise ValueError("The working LP must have a positive trace cap")
    trace_row = np.r_[dirs.traces, trace] / trace_limit
    rows = json.loads(distribution.read_bytes())
    masks = np.array([h for h, _ in rows], dtype=np.uint64)
    mass = np.array([float(Fraction(w)) for _, w in rows])
    support = np.searchsorted(model.hosts, masks)
    if (
        not len(mass)
        or not np.isfinite(mass).all()
        or len(np.unique(support)) != len(mass)
        or np.any(support >= len(model.hosts))
        or not np.array_equal(model.hosts[support], masks)
    ):
        raise ValueError("Invalid witness support or mass")
    committed = np.array(state["ids"], np.int32)
    if len(committed) == 0 or not np.array_equal(committed, np.unique(committed)):
        raise ValueError("Expected sorted, unique committed host indices")
    ids = np.union1d(committed, support) if extend else committed
    witness_hash = sha(distribution)
    details = {}
    if declared_hosts is not None:
        declared = json.loads(declared_hosts.read_bytes())
        if not declared or any(
            type(h) is not int or not 0 <= h < 1 << 35 for h in declared
        ):
            raise ValueError("Expected a nonempty list of seven-vertex masks")
        masks_declared = np.asarray(declared, dtype=np.uint64)
        extra = np.searchsorted(model.hosts, masks_declared)
        if (
            not np.array_equal(np.unique(masks_declared), masks_declared)
            or np.any(extra == len(model.hosts))
            or not np.array_equal(model.hosts[extra], masks_declared)
            or not np.all(np.isin(ids, extra))
        ):
            raise ValueError("Declared hosts must be legal, sorted and contain the requested rows")
        ids = extra
        details["declared_host_file_sha256"] = sha(declared_hosts)
    operators = model.operators(ids)

    def columns(op, indices):
        return np.column_stack(
            (dirs.columns(op), scores[indices] - model.edge[indices])
        )

    cols = columns(operators, ids)
    norms = np.maximum(np.max(abs(cols), axis=0), trace_row)
    norms[norms == 0] = 1
    outside = ~np.isin(support, ids)
    if outside.any():
        supplied_op = model.operators(support)
        moments = columns(supplied_op, support).T @ mass
        minimum, _ = model.price(supplied_op, mass, 1)
        del supplied_op
    else:
        arranged = np.zeros(len(ids))
        arranged[np.searchsorted(ids, support)] = mass
        moments = cols.T @ arranged
        minimum, _ = model.price(operators, arranged, 1)
    density = float(model.edge[support] @ mass)
    scaled = (moments + trace_slack * trace_row) / norms
    worst = int(np.argmin(scaled))
    # The incumbent is itself the last aggregate column. A unit multiplier on
    # that column gives the full-catalog feasible dual of value target when
    # its trace fits the cap. Both primal and dual objectives are in the
    # original LP units. A distribution outside the declared host set also
    # violates the support condition, even if its moment inequalities pass.
    actual_maximum = objective = target
    dual_trace = trace
    if retained_dual is not None:
        objective = retained_certificate(
            model, dirs, incumbent, retained_dual,
            capture["state_sha256"], witness_hash,
        )
        actual_maximum = float(incumbent.scores.max())
        dual_trace = incumbent.trace
        details.update(
            retained_dual_sha256=sha(retained_dual),
            reconstructed_dual_maximum=actual_maximum,
            proposed_dual_objective=objective,
            reconstructed_dual_trace=dual_trace,
        )
    supplied = {
        "mass_outside_declared_hosts": float(abs(mass[outside]).sum()),
        "unit_mass": abs(float(mass.sum()) - 1),
        "negative_mass": max(0.0, float(-mass.min())),
        "stationarity": abs(float(model.station[support] @ mass)),
        "scaled_cut_violation": max(0.0, float(-scaled[worst])),
        "trace_slack": trace_slack,
        "aggregate_dual_trace_violation": max(0.0, dual_trace / trace_limit - 1),
        "aggregate_dual_host_violation": max(0.0, actual_maximum - objective),
        "density_gap": abs(actual_maximum - density),
        "working_duality_gap": abs(objective - density + trace_slack),
        "negative_eigenvalue": max(0.0, -minimum),
    }
    if retained_dual is not None:
        supplied["full_maximum_to_working_objective"] = abs(actual_maximum - objective)
    supplied_working_pass = all(np.isfinite(v) and v < tolerance for v in supplied.values())
    # Evaluate each Gram pairing on the complete support of both the supplied
    # witness and the freshly solved LP, including any undeclared host masses.
    union = np.union1d(ids, support) if outside.any() else ids
    common_operators = model.operators(union) if outside.any() else operators
    on_support = np.searchsorted(union, support)
    on_resolved = np.searchsorted(union, ids)
    def pairing_data(source):
        rows = block_pairing_rows(model, source, union, common_operators)
        return rows, source.scores.max() - source.scores[union]

    def measure_pairings(data, positions, weights):
        rows, slack = data
        return dict(average_host_slack=abs(float(slack[positions] @ weights)),
                    sum_absolute_block_pairings=float(np.abs(rows[:, positions] @ weights).sum()))

    retained_pairings = pairing_data(incumbent)
    supplied.update(measure_pairings(retained_pairings, on_support, mass))
    y, dual, linear_error, basis = master(
        model.edge[ids],
        model.station[ids],
        cols,
        ids,
        None,
        state["iteration"] + 1,
        trace_row=trace_row,
        objective_center=target,
    )
    if selected_incumbent is not None:
        # The primary method interpolates on the full catalogue after solving
        # the restricted LP. Its selected certificate and raw LP dual can differ.
        reported = json.loads(selected_incumbent.read_bytes())
        upper = float(reported["upper"])
        if (
            tuple(reported["aux"]) != AUXILIARY
            or not np.isfinite(upper)
            or not np.isfinite(float(reported["stationarity"]))
            or any(not 0 < float(w) < float("inf") for _, _, w in reported["terms"])
        ):
            raise ValueError("Invalid selected certificate")
        del reported
        selected = Incumbent(model, selected_incumbent)
        maximum = float(selected.scores.max())
        if not np.isfinite(maximum) or abs(maximum - upper) > 1e-9:
            raise ValueError("Selected certificate does not reconstruct on this model")
        bound = float(-dual[0])
        reduced_cost = model.edge[ids] + dual[0] + dual[1] * model.station[ids] + cols @ dual[2:]
        checks = {
            "mass_outside_declared_hosts": supplied["mass_outside_declared_hosts"],
            "unit_mass": supplied["unit_mass"],
            "negative_mass": supplied["negative_mass"],
            "stationarity": supplied["stationarity"],
            "scaled_cut_violation": supplied["scaled_cut_violation"],
            "working_dual_nonnegativity": max(0.0, float(-min(dual[2:] * norms))),
            "working_dual_host_violation": max(0.0, float(max(reduced_cost))),
            "working_dual_trace_violation": max(0.0, float(trace_row @ dual[2:] - 1)),
            "working_duality_gap": abs(bound - density + trace_slack),
            "trace_slack": trace_slack,
            "negative_eigenvalue": supplied["negative_eigenvalue"],
            "selected_gap_to_density": abs(maximum - density),
            "selected_gap_to_working_objective": abs(maximum - bound),
        }
        details["selected_incumbent_replay"] = {
            "selected_incumbent_sha256": sha(selected_incumbent),
            "selected_catalogue_maximum": maximum,
            "working_objective": bound,
            "supplied_density": density,
            "working_within_tolerance": all(np.isfinite(v) and v < tolerance for v in checks.values()),
        }
        checks.update(measure_pairings(pairing_data(selected), on_support, mass))
        details["selected_incumbent_replay"].update(residuals=checks, within_tolerance=all(
            np.isfinite(v) and v < tolerance for v in checks.values()))
    eigenvalue, _ = model.price(operators, y, 1)
    resolved = {
        "incumbent": actual_maximum,
        "master": float(-dual[0]),
        "lp_residual": linear_error,
        "min_eigenvalue": eigenvalue,
        "incumbent_gap": abs(actual_maximum - float(model.edge[ids] @ y)),
        "auxiliary_slack": basis["auxiliary_slack"],
        **measure_pairings(retained_pairings, on_resolved, y),
    }
    error = terminal_error(resolved)
    return {
        "state_sha256": capture["state_sha256"],
        "incumbent_sha256": capture["incumbent_sha256"],
        "scores_sha256": score_hash,
        "full_catalog_reconstruction_error": reconstruction_error,
        "distribution_sha256": witness_hash,
        **details,
        "committed_round": state["iteration"],
        "extended_to_witness_support": extend,
        "committed_hosts": len(committed),
        "declared_hosts": len(ids),
        "retained_squares_and_aggregates": len(norms),
        "trace_cap": trace_limit,
        "worst_supplied_cut_index": worst,
        "worst_supplied_cut_scale": float(norms[worst]),
        "supplied_residuals": supplied,
        "resolved_working_lp": resolved,
        "resolved_primary_stopping_error": error,
        "tolerance": tolerance,
        "supplied_working_within_tolerance": supplied_working_pass,
        "supplied_within_tolerance": all(np.isfinite(v) and v < tolerance for v in supplied.values()),
        "resolved_within_tolerance": error < tolerance,
    }


# --- Pricing input preparation ---

def prepare_pricing_inputs(model, run, checkpoint, exchange, projected, output, iteration):
    origin = json.loads((run / "origin.json").read_bytes())
    state = json.loads((checkpoint / "state.json").read_bytes())
    if (
        state["iteration"] != iteration
        or state["origin"] != origin
        or origin["initial_host_masks"] != [0]
        or origin["initial_directions"] != 0
        or origin != json.loads((checkpoint / "origin.json").read_bytes())
    ):
        raise ValueError(
            "Expected this arm's completed cold checkpoint at the requested round"
        )
    pointer = state["incumbent_checkpoint"]
    slot = pointer["slot"]
    incumbent = checkpoint / f".incumbent-{slot}.json"
    catalogue = np.load(model / "hosts.npy", mmap_mode="r")
    scores = np.load(checkpoint / f".scores-{slot}.npy", mmap_mode="r")
    capture = {
        "round": iteration,
        "slot": slot,
        "maximum": pointer["maximum"],
        "state_sha256": sha(checkpoint / "state.json"),
        "incumbent_sha256": sha(incumbent),
    }
    if (
        capture["incumbent_sha256"] != sha(run / f"incumbent-{iteration}.json")
        or scores.shape != catalogue.shape
        or scores.max() != pointer["maximum"]
    ):
        raise ValueError("The committed aggregate, scores and cold incumbent disagree")
    if (checkpoint / "capture.json").is_file() and json.loads(
        (checkpoint / "capture.json").read_bytes()
    ) != capture:
        raise ValueError("Existing capture differs from the working model")
    ids = state["ids"]
    if not ids or any(type(i) is not int or not 0 <= i < len(catalogue) for i in ids):
        raise ValueError("Invalid working host indices")
    masks = set(map(int, catalogue[ids]))
    # The primary journal retains every fourth witness and the milestone itself.
    rounds = [r for r in range(max(1, iteration - 48), iteration + 1)
              if r % 4 == 0 or r == iteration]
    files = [run / "witnesses" / f"round-{r}.json" for r in rounds]
    exchange_law = exchange / "witness/distribution.json"
    if not exchange_law.is_file():
        exchange_law = exchange / "distribution.json"
    files.append(exchange_law)
    if projected is not None:
        files.append(projected / "distribution.json")
    for path in files:
        masks.update(mask for mask, _ in json.loads(path.read_bytes()))
    masks = sorted(masks)
    idx = np.searchsorted(catalogue, np.array(masks, dtype=np.uint64))
    if idx[-1] >= len(catalogue) or not np.array_equal(catalogue[idx], masks):
        raise ValueError(
            "A pricing witness contains a host outside the generated catalogue"
        )
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        for path in [
            checkpoint / "state.json",
            checkpoint / "origin.json",
            incumbent,
            checkpoint / f".scores-{slot}.npy",
        ]:
            try:
                os.link(path, stage / path.name)
            except OSError as e:
                if e.errno != errno.EXDEV:
                    raise
                shutil.copyfile(path, stage / path.name)
        if (
            sha(stage / "state.json") != capture["state_sha256"]
            or sha(stage / incumbent.name) != capture["incumbent_sha256"]
        ):
            raise ValueError("The source changed during capture")
        (stage / "capture.json").write_text(json.dumps(capture, indent=2) + "\n")
        (stage / "initial-hosts.json").write_text(
            json.dumps(masks, separators=(",", ":"))
        )
        stage.rename(output)


# --- Working host pricing ---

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


# --- Projected exchange comparison ---

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as data:
        for part in iter(lambda: data.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def compare_projected(run, source, dest, mode):
    inputs = json.loads((dest / "inputs.json").read_bytes())
    lineage = json.loads((source / "lineage.json").read_bytes())
    origin = json.loads((run / "origin.json").read_bytes())
    rounds = inputs["primary_round"]
    if (
        origin["initial_host_masks"] != [0]
        or origin["initial_directions"] != 0
        or origin["perturb"] != inputs["perturbation"]
        or origin.get("stationarity", True) != inputs["stationarity"]
        or inputs["exchange_epochs"] != lineage["epochs"]
        or rounds != lineage["primary_round"]
    ):
        raise ValueError("Incompatible model settings or exchange checkpoint")
    sources = {
        "origin_sha256": run / "origin.json",
        "incumbent_sha256": run / f"incumbent-{rounds}.json",
        "witness_sha256": run / "witnesses" / f"round-{rounds}.json",
        "candidate_sha256": source / "candidate.json",
    }
    if any(digest(path) != lineage[key] for key, path in sources.items()):
        raise ValueError("Changed source or primary cold run")
    before, after = read_proof(source), read_proof(dest)
    original = json.loads((source / "provenance.json").read_bytes())
    new = json.loads((dest / "provenance.json").read_bytes())
    if (
        inputs["origin_sha256"] != lineage["origin_sha256"]
        or inputs["source_sha256"] != lineage["candidate_sha256"]
        or inputs["source_sha256"] != original["source_sha256"]
        or inputs["distribution_sha256"] != digest(source / "witness/distribution.json")
        or inputs["certificate_sha256"] != before["sha256"]
        or new["source_sha256"] != digest(dest / "candidate.json")
        or new["source_file"] != mode + ".json"
        or bool(after["perturbation_squares"]) != origin["perturb"]
    ):
        raise ValueError("Candidate, source witness or exact certificate has changed")
    journal = [
        json.loads(row, parse_float=Fraction)
        for row in (dest / "iterations.jsonl").read_bytes().splitlines()
    ]
    if [r["step"] for r in journal] != list(range(len(journal))) or not 0 < len(
        journal
    ) <= inputs["steps"]:
        raise ValueError("Invalid pricing journal")
    last = journal[-1][mode]["best"]
    candidate = json.loads((dest / "candidate.json").read_bytes(), parse_float=Fraction)
    if (
        Fraction(candidate["upper"]) != last
        or candidate["iteration"] != rounds
        or candidate["aux"] != [9, 16]
        or abs(last - Fraction(after["maximum"])) > Fraction(1, 10**8)
    ):
        raise ValueError("The final journal does not match the candidate and its proof")
    if mode == "psd":
        residual = json.loads((dest / "numerical-residuals.json").read_bytes())
        if (
            residual["candidate_sha256"] != new["source_sha256"]
            or residual["distribution_sha256"] != digest(dest / "distribution.json")
            or journal[residual["step"]][mode]["best"] != last
        ):
            raise ValueError(
                "PSD host distribution or best step differs from the saved solution"
            )
    return {
        "round": rounds,
        "source_epochs": lineage["epochs"],
        "pricing_steps": len(journal),
        "mode": mode,
        "source_certificate_sha256": before["sha256"],
        "certificate_sha256": after["sha256"],
        "source_target": before["target"],
        "target": after["target"],
        "exact_maximum": after["maximum"],
        "target_reduction": str(Fraction(before["target"]) - Fraction(after["target"])),
        "maximum_reduction": str(
            Fraction(before["maximum"]) - Fraction(after["maximum"])
        ),
        "squares": after["squares"],
        "perturbation_squares": after["perturbation_squares"],
    }


def compare_modes(run, source, dest):
    diagonal = dest / "diagonal"
    for name in ("inputs.json", "iterations.jsonl"):
        if (dest / name).read_bytes() != (diagonal / name).read_bytes():
            raise ValueError(
                "The diagonal and full PSD proofs use different pricing runs"
            )
    psd = compare_projected(run, source, dest, "psd")
    diag = compare_projected(run, source, diagonal, "diagonal")
    return {
        "round": psd["round"],
        "source_epochs": psd["source_epochs"],
        "pricing_steps": psd["pricing_steps"],
        "source_certificate_sha256": psd["source_certificate_sha256"],
        "diagonal_certificate_sha256": diag["certificate_sha256"],
        "psd_certificate_sha256": psd["certificate_sha256"],
        "diagonal_target": diag["target"],
        "psd_target": psd["target"],
        "attained_target_difference": str(
            Fraction(diag["target"]) - Fraction(psd["target"])
        ),
        "attained_maximum_difference": str(
            Fraction(diag["exact_maximum"]) - Fraction(psd["exact_maximum"])
        ),
    }


def compare_budgets(short, long):
    """Check that changing the step budget preserves the shared numerical trajectory."""
    def journal(folder):
        return [json.loads(r, parse_float=Fraction) for r in (folder / "iterations.jsonl").read_bytes().splitlines()]

    summary = {}
    for arm in ("without-root", "with-root"):
        a, b = short / arm, long / arm
        earlier, later = (json.loads((p / "inputs.json").read_bytes()) for p in (a, b))
        n, m = earlier.pop("steps"), later.pop("steps")
        left, right = journal(a), journal(b)
        if (earlier != later or not 0 < n < m or len(left) != n
                or not n <= len(right) <= m or right[:n] != left):
            raise ValueError("The budgets, inputs or complete pricing journals do not form a matched prefix")
        proofs = []
        for folder, records in ((a, left), (b, right)):
            proof = read_proof(folder)
            record = json.loads((folder / "comparison.json").read_bytes())
            if (record["pricing_steps"] != len(records)
                    or record["certificate_sha256"] != proof["sha256"]
                    or record["exact_maximum"] != proof["maximum"]
                    or record["source_certificate_sha256"] != earlier["certificate_sha256"]):
                raise ValueError("The exact certificate differs from the pricing comparison")
            proofs.append(proof)
        if len(right) == n and proofs[0]["sha256"] != proofs[1]["sha256"]:
            raise ValueError("Equal-length identical histories produced different exact certificates")
        summary[arm] = {
            "short_budget": n, "long_budget": m,
            "identical_complete_steps": n, "extra_steps": len(right) - n,
            "source_certificate_sha256": earlier["certificate_sha256"],
            "short_certificate_sha256": proofs[0]["sha256"],
            "long_certificate_sha256": proofs[1]["sha256"],
            "exact_maximum_reduction": str(Fraction(proofs[0]["maximum"]) - Fraction(proofs[1]["maximum"])),
            "target_reduction": str(Fraction(proofs[0]["target"]) - Fraction(proofs[1]["target"])),
        }
    return summary


# --- Exchange checkpoint pricing ---

def prepare_exchange_checkpoint(model_dir, run, checkpoint, exchange, out, projected=None):
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    origin = json.loads((run / "origin.json").read_bytes())
    lineage = json.loads((exchange / "lineage.json").read_bytes())
    epoch = json.loads((exchange / "epoch.json").read_bytes())
    provenance = json.loads((exchange / "provenance.json").read_bytes())
    proof = read_proof(exchange)
    round_number = capture["round"]
    slot = capture["slot"]
    source = exchange / "candidate.json"
    if not (
        origin["initial_host_masks"] == [0] and origin["initial_directions"] == 0
        and slot in (0, 1)
        and round_number == lineage["primary_round"] == provenance["solution_iteration"]
        and epoch["epoch"] == lineage["epochs"]
        and sha(run / "origin.json") == sha(checkpoint / "origin.json") == lineage["origin_sha256"]
        and sha(checkpoint / "state.json") == capture["state_sha256"]
        and sha(checkpoint / f".incumbent-{slot}.json") == capture["incumbent_sha256"]
        == lineage["incumbent_sha256"] == sha(run / f"incumbent-{round_number}.json")
        and lineage["witness_sha256"] == sha(run / "witnesses" / f"round-{round_number}.json")
        and sha(source) == lineage["candidate_sha256"] == provenance["source_sha256"]
        and proof["sha256"] == provenance["certificate_sha256"]
    ):
        raise ValueError("The exchange and the committed working model have different origins")
    expected_maximum = epoch["achieved"]
    correction = {}
    if projected is not None:
        checked = compare_projected(run, exchange, projected, "psd")
        if checked != json.loads((projected / "comparison.json").read_bytes()):
            raise ValueError("The projected checkpoint differs from its archived comparison")
        source = projected / "candidate.json"
        expected_maximum = float(Fraction(checked["exact_maximum"]))
        correction = {"projected_certificate_sha256": checked["certificate_sha256"],
                      "projected_inputs_sha256": sha(projected / "inputs.json")}
    state = json.loads((checkpoint / "state.json").read_bytes())
    if (state["origin"] != origin or state["iteration"] != round_number
            or state["incumbent_checkpoint"]["slot"] != slot):
        raise ValueError("The captured round does not match the working model")
    model = Seven(model_dir, origin["perturb"], stationarity=origin.get("stationarity", True))
    shutil.copyfile(source, out / "best.json")
    replacement = Incumbent(model, out / "best.json").checkpoint(round_number)
    if not (replacement["trace"] <= state["trace_limit"]
            and abs(replacement["maximum"] - expected_maximum) < 1e-11
            and replacement["maximum"] < capture["maximum"]):
        raise ValueError("The exchange failed the trace-cap or host-score check")
    state["incumbent_checkpoint"] = replacement
    atomic(out / "state.json", state)
    shutil.copyfile(run / "origin.json", out / "origin.json")
    slot = replacement["slot"]
    atomic(out / "capture.json", dict(
        round=round_number, slot=slot, maximum=replacement["maximum"],
        state_sha256=sha(out / "state.json"), incumbent_sha256=sha(source),
        scores_sha256=sha(out / f".scores-{slot}.npy"),
        source_state_sha256=capture["state_sha256"], exchange_lineage=lineage, **correction,
    ))


# --- Working-LP dual expansion ---

def decimal_string(value):
    """Return the exact terminating decimal of a rational built from decimal inputs."""
    n, d = value.as_integer_ratio()
    twos = (d & -d).bit_length() - 1
    d >>= twos
    fives = 0
    while d % 5 == 0:
        d //= 5
        fives += 1
    if d != 1:
        raise ValueError("Expected a terminating decimal input")
    places = max(twos, fives)
    integer = abs(n) * 2 ** (places - twos) * 5 ** (places - fives)
    whole, tail = divmod(integer, 10**places)
    text = f"{whole}.{tail:0{places}d}" if places else str(whole)
    return "-" + text if n < 0 else text


def expand(state_dir, recipe_file):
    recipe = json.loads(recipe_file.read_bytes(), parse_float=Fraction)
    capture = json.loads((state_dir / "capture.json").read_bytes())
    raw = (state_dir / "state.json").read_bytes()
    if sha256(raw).hexdigest() != capture["state_sha256"] or recipe["state_sha256"] != capture["state_sha256"]:
        raise ValueError("The dual and the committed state disagree")
    state = json.loads(raw, parse_float=Fraction)
    origin = json.loads((state_dir / "origin.json").read_bytes())
    if (state["origin"] != origin or origin["initial_host_masks"] != [0]
            or origin["initial_directions"] != 0 or state["iteration"] != capture["round"]
            or state["incumbent_checkpoint"]["slot"] != capture["slot"]):
        raise ValueError("The saved working model does not match its cold-start capture")
    raw = (state_dir / f".incumbent-{capture['slot']}.json").read_bytes()
    if sha256(raw).hexdigest() != capture["incumbent_sha256"]:
        raise ValueError("Incumbent hash mismatch")
    previous = json.loads(raw, parse_float=Fraction)
    if previous["aux"] != origin["aux"]:
        raise ValueError("The incumbent and working state use different auxiliaries")
    weights = list(map(Fraction, recipe["weights"]))
    indices = recipe["selected_indices"]
    columns = state["directions"]
    if (
        len(weights) != len(indices) + 1
        or min(weights) < 0
        or any(type(i) is not int or not 0 <= i < len(columns) for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Invalid selection of working columns")
    sums = defaultdict(Fraction)
    for block, vector, weight in previous["terms"]:
        sums[tuple(block), tuple(vector)] += weights[0] * Fraction(weight)
    for index, weight in zip(indices, weights[1:]):
        if weight:
            block, item = columns[index]
            terms = item["terms"] if isinstance(item, dict) else [(item, 1)]
            for vector, scale in terms:
                sums[tuple(block), tuple(vector)] += weight * Fraction(scale)
    if min(sums.values(), default=0) < 0:
        raise ValueError("Negative square weight in expanded dual")
    station = weights[0] * Fraction(previous["stationarity"]) + Fraction(recipe["extra_stationarity"])
    if not origin.get("stationarity", True) and station:
        raise ValueError("Station-free working dual has a nonzero degree multiplier")
    return dict(
        iteration=state["iteration"] + 1,
        aux=previous["aux"],
        upper=decimal_string(Fraction(recipe["actual_maximum"])),
        stationarity=decimal_string(station),
        terms=[(b, v, decimal_string(w)) for (b, v), w in sums.items() if w],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare captured working state and initial pricing hosts.")
    for name in ("model", "run", "checkpoint", "exchange"):
        p_prep.add_argument(name, type=Path)
    p_prep.add_argument("projected", type=Path, nargs="?")
    p_prep.add_argument("output", type=Path)
    p_prep.add_argument("--round", type=int, default=950)

    p_price = sub.add_parser("price", help="Install spectral-exchange incumbent and run full-catalog host pricing.")
    for key in ("model", "run", "checkpoint", "exchange", "declared_hosts", "output"):
        p_price.add_argument(key, type=Path)
    p_price.add_argument("--gap-tolerance", type=float, default=5e-9)
    p_price.add_argument("--projected", type=Path)

    p_exp = sub.add_parser("export", help="Expand a priced working-LP dual into weighted square vectors.")
    p_exp.add_argument("state_dir", type=Path)
    p_exp.add_argument("dual", type=Path)
    p_exp.add_argument("output", type=Path)

    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare_pricing_inputs(args.model, args.run, args.checkpoint, args.exchange, args.projected, args.output, args.round)
    elif args.cmd == "price":
        if args.output.exists():
            parser.error("Use a new output directory")
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
            result = Path(directory) / "result"
            checkpoint = result / "checkpoint"
            pricing = result / "pricing"
            checkpoint.mkdir(parents=True)
            pricing.mkdir()
            prepare_exchange_checkpoint(args.model, args.run, args.checkpoint, args.exchange, checkpoint, args.projected)
            solve(args.model, checkpoint, args.declared_hosts, pricing, 16, args.gap_tolerance)
            result.rename(args.output)
    elif args.cmd == "export":
        solution = expand(args.state_dir, args.dual)
        args.output.write_text(json.dumps(solution, separators=(",", ":")) + "\n")
