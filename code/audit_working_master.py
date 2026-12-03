"""Resolve a committed working LP and measure a supplied distribution against its actual columns."""

import argparse
from fractions import Fraction
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from search import AUXILIARY, Directions, Incumbent, Seven, block_pairing_rows, master, terminal_error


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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for argument in ("cache", "state", "incumbent", "distribution"):
        p.add_argument(argument, type=Path)
    p.add_argument("--trace-slack", type=float, default=0.0)
    p.add_argument(
        "--retained-dual", type=Path,
        help="Reconstruct a dual using the incumbent and indexed retained cuts.",
    )
    p.add_argument(
        "--declared-hosts", type=Path,
        help="Sorted legal host masks of an enlarged working LP.",
    )
    p.add_argument(
        "--selected-incumbent", type=Path,
        help="Check the supplied host weights against the re-solved dual and a selected full-catalogue certificate.",
    )
    p.add_argument(
        "--extend-support",
        action="store_true",
        help="Also admit the supplied distribution's hosts as LP variables.",
    )
    p.add_argument("--tolerance", type=float, default=1e-7)
    args = p.parse_args()
    print(
        json.dumps(
            audit(
                args.cache,
                args.state,
                args.incumbent,
                args.distribution,
                args.trace_slack,
                args.extend_support,
                args.tolerance,
                args.retained_dual,
                args.declared_hosts,
                args.selected_incumbent,
            ),
            indent=2,
        )
    )
