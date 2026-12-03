"""Minimize full SDP residuals over convex combinations of same-arm host distributions."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import mosek
import numpy as np
from audit_working_master import sha
from compare import read_proof
from primal_atom_solver import cheaper_reweightings, grouped_laws, search_atoms
from refine_priced_witness import append_rows, eigenmodes, read_mass
from search import Directions, Seven, atomic, save_distribution, weighted_gram


def solve_supporting_plane(rows, block_means, price, *, separating=False):
    """Solve the dual minimax LP and recover atom probabilities from its inequalities."""
    unit = 1e-7
    tests, atoms = rows.shape
    blocks = len(block_means)
    envelope, value = tests + blocks, tests + blocks + 1
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 2)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        for tol in (
            mosek.dparam.intpnt_tol_pfeas,
            mosek.dparam.intpnt_tol_dfeas,
            mosek.dparam.intpnt_tol_rel_gap,
        ):
            task.putdouparam(tol, 1e-11)
        task.appendvars(value + 1)
        task.putvarboundsliceconst(0, tests, mosek.boundkey.lo, 0.0, 0.0)
        task.putvarboundsliceconst(tests, value + 1, mosek.boundkey.fr, 0.0, 0.0)
        task.putvarbound(envelope, mosek.boundkey.lo, 0.0, 1.0)
        task.putcj(value, -1.0)
        # A supporting plane of the residual has nonnegative row multipliers
        # and sum(a) + max(abs(b)) <= 1 for the absolute block pairings.
        budget = np.r_[np.ones(tests), np.zeros(blocks), 1.0, 0.0]
        append_rows(task, budget[None, :], np.ones(1), mosek.boundkey.up)
        signs = np.vstack((np.eye(blocks), -np.eye(blocks)))
        limits = np.column_stack(
            (
                np.zeros((2 * blocks, tests)),
                signs,
                -np.ones(2 * blocks),
                np.zeros(2 * blocks),
            )
        )
        append_rows(task, limits, np.zeros(2 * blocks), mosek.boundkey.up)
        scales = np.maximum(
            unit, np.maximum(abs(rows).max(axis=0), abs(block_means).max(axis=0))
        )
        host_rows = np.column_stack(
            (rows.T, block_means.T, np.zeros(atoms), np.full(atoms, -unit))
        )
        start = task.getnumcon()
        append_rows(
            task, host_rows / scales[:, None], np.zeros(atoms), mosek.boundkey.lo
        )
        stop = task.optimize()
        st = mosek.soltype.itr
        if not task.solutiondef(st):
            raise ArithmeticError(
                f"No dual minimax solution after the primal LP stalled: {stop}"
            )
        x = np.asarray(task.getxx(st))
        mass = np.maximum(0.0, np.asarray(task.gety(st))[start:] * unit / scales)
        activities = np.asarray(task.getxc(st))[start:] if price else None
    if not np.isfinite(x).all() or not np.isfinite(mass).all() or mass.sum() <= 0:
        raise ArithmeticError(
            "Nonfinite supporting plane or empty recovered probability law"
        )
    mass /= mass.sum()
    linear, signed = np.maximum(0.0, x[:tests]), x[tests:envelope]
    size = max(1.0, linear.sum() + abs(signed).max())
    linear, signed = linear / size, signed / size
    costs = linear @ rows + signed @ block_means
    floor = np.min(costs)
    attained = max(0.0, (rows @ mass).max(), abs(block_means @ mass).sum())
    gap = attained - floor
    tight = gap <= max(2e-10, 0.002 * attained)
    if gap < -1e-13 or (not tight and not separating):
        raise ArithmeticError(
            f"Recovered supporting-plane LP has excessive measured gap {gap}: {stop}"
        )
    if price:
        cost_error = np.max(abs((costs - floor) / scales - activities))
        return (
            mass,
            attained,
            (-floor / unit, linear / unit, signed / unit),
            "supporting-plane" if tight else "separation-trial",
            float(cost_error),
        )
    return mass, attained


def solve_mixture(rows, block_means, *, price=False, separating=False):
    count = rows.shape[1]
    blocks = len(block_means)
    unit = 1e-7
    scales = np.maximum(
        1.0, np.maximum(abs(rows).max(axis=0), abs(block_means).max(axis=0)) / unit
    )
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 2)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.dual_simplex)
        task.putdouparam(mosek.dparam.basis_tol_x, 1e-9)
        task.putdouparam(mosek.dparam.basis_tol_s, 1e-9)
        task.appendvars(count + 1 + blocks)
        task.putvarboundsliceconst(0, count + 1 + blocks, mosek.boundkey.lo, 0.0, 0.0)
        task.putcj(count, 1.0)
        append_rows(task, (1.0 / scales)[None, :], np.ones(1), mosek.boundkey.fx)

        def at_most_zero(matrix):
            scale = abs(matrix).max(axis=1)
            append_rows(
                task, matrix / scale[:, None], np.zeros(len(matrix)), mosek.boundkey.up
            )
            return scale

        row_scale = at_most_zero(
            np.column_stack((rows / scales, np.full(len(rows), -unit)))
        )
        signs = np.vstack((block_means, -block_means)) / scales
        block_scale = at_most_zero(
            np.column_stack(
                (signs, np.zeros(2 * blocks), -unit * np.tile(np.eye(blocks), (2, 1)))
            )
        )
        at_most_zero(np.r_[np.zeros(count), -1.0, np.ones(blocks)][None, :])
        task.optimize()
        st = mosek.soltype.bas
        method = "simplex"
        if not task.solutiondef(st) or task.getsolsta(st) != mosek.solsta.optimal:
            task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
            task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
            for parameter in (
                mosek.dparam.intpnt_tol_pfeas,
                mosek.dparam.intpnt_tol_dfeas,
                mosek.dparam.intpnt_tol_rel_gap,
            ):
                task.putdouparam(parameter, 1e-11)
            task.optimize()
            st = mosek.soltype.itr
            method = "interior"
            if not task.solutiondef(st) or task.getsolsta(st) != mosek.solsta.optimal:
                return solve_supporting_plane(
                    rows, block_means, price, separating=separating
                )
        sol = np.asarray(task.getxx(st))
        if price:
            dual = np.asarray(task.gety(st))
            linear = -dual[1 : 1 + len(rows)] / row_scale
            signed = -dual[1 + len(rows) : -1] / block_scale
            prices = (-dual[0], linear, signed[:blocks] - signed[blocks:])
            observed = prices[0] + linear @ rows + prices[2] @ block_means
            solver_cost = np.asarray(task.getslx(st))[:count]
            reduced_cost_error = float(np.max(abs(observed / scales - solver_cost)))
            native_prices = np.allclose(
                observed / scales, solver_cost, rtol=1e-7, atol=2e-7
            )
    weights = np.maximum(0.0, sol[:count]) / scales
    weights /= weights.sum()
    predicted = max(0.0, max(rows @ weights), abs(block_means @ weights).sum())
    if not np.isfinite(predicted) or abs(predicted - sol[count] * unit) > max(
        2e-10, 0.002 * predicted
    ):
        raise ArithmeticError(
            f"Evaluated residual {predicted} disagrees with {method} epigraph {sol[count] * unit}"
        )
    if not price:
        return weights, predicted
    if native_prices:
        return weights, predicted, prices, method, reduced_cost_error
    # A degenerate basic solution can have unreliable dual multipliers. Price
    # the next atoms by a subgradient of the evaluated objective in that case.
    evaluated_rows = rows @ weights
    evaluated_blocks = block_means @ weights
    linear = np.zeros(len(rows))
    signed = np.zeros(blocks)
    if evaluated_rows.max() >= abs(evaluated_blocks).sum():
        linear[evaluated_rows.argmax()] = 1.0 / unit
    else:
        signed = np.sign(evaluated_blocks) / unit
    return (
        weights,
        predicted,
        (-predicted / unit, linear, signed),
        "subgradient",
        reduced_cost_error,
    )


def physical_domain(model, ids, operators, initial, extra, means, output, iterations):
    """Solve physical residual relaxations on every declared host with no movement box."""
    rows = np.vstack((extra, -extra))
    mass = initial
    best = np.inf
    strongest = 0.0
    directions = []
    for iteration in range(iterations):
        modes = eigenmodes(model, operators, mass)
        residual = max(0.0, max(rows @ mass), abs(means @ mass).sum(), -modes[0][0])
        if residual < best:
            best = residual
            save_distribution(output / "distribution.json", model.hosts, ids, mass)
        new = []
        for value, key, vectors in modes:
            if value >= -max(2e-8, 0.1 * strongest):
                break
            spec = model.blocks[key]
            for v in vectors[:, :3].T:
                z = np.rint(v / abs(v).max() * (1 << 22)).astype(np.int64)
                z_float = z.astype(float)
                gram = np.outer(z_float, z_float) / (z_float @ z_float)
                coeff = model.compress(spec, gram) * spec["norm"]
                new.append(-(operators[key] @ coeff))
                directions.append({"block": key, "vector": z.tolist()})
        if new:
            rows = np.vstack((rows, new))
        mass, predicted, (_, linear, pair), method, cost_error = solve_mixture(
            rows, means, price=True, separating=True
        )
        linear = np.maximum(linear, 0.0)
        norm = linear.sum() + abs(pair).max()
        if not np.isfinite(norm):
            raise ArithmeticError("Invalid physical residual support plane")
        if norm > 0:
            linear = linear / norm
            pair = pair / norm
        floor = np.min(linear @ rows + pair @ means)
        if floor > predicted + 2e-10:
            raise ArithmeticError("Physical residual floor exceeds a primal test value")
        if floor > strongest:
            strongest = float(floor)
            atomic(
                output / "plane.json",
                {
                    "iteration": iteration,
                    "lower": float(floor),
                    "rays": directions,
                    "linear_weights": linear.tolist(),
                    "gram_weights": pair.tolist(),
                },
            )
        print(
            json.dumps(
                {
                    "iteration": iteration,
                    "physical_residual": residual,
                    "best": best,
                    "priced_rays": len(new),
                    "declared_hosts": len(ids),
                    "test_rows": len(rows),
                    "sample_objective": predicted,
                    "sample_floor": float(floor),
                    "sample_upper_minus_floor": float(predicted - floor),
                    "strongest_declared_floor": strongest,
                    "pricing_method": method,
                    "scaled_reduced_cost_error": cost_error,
                }
            ),
            flush=True,
        )
        if (
            residual < 9.8e-8
            or strongest > 1.01e-7
            or (not new and residual <= floor + 2e-10)
        ):
            break


def certificate_pairings(model, operators, cert):
    means = []
    for block in cert["blocks"]:
        key = tuple(block[k] for k in ("s", "l", "root", "second"))
        spec = model.blocks[key]
        if spec["flags"] != block["flags"]:
            raise ValueError("Unexpected flag order")
        gram = weighted_gram([(v, w / cert["den"]) for w, v in block["terms"]])
        table = model.compress(spec, gram) * spec["norm"]
        means.append(operators[key] @ table)
    return np.asarray(means)


def fit(
    cache,
    checkpoint,
    proof,
    inputs,
    out,
    iterations,
    partitions,
    price_hosts=0,
    tilt=False,
    global_physical=False,
    cone_rank=0,
    price_splits=False,
    mixture_radius=None,
    transport_radius=None,
    transport_host_budget=0,
    free_degree_histogram=False,
    historical_run=None,
    historical_rounds=(),
):
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    if sha(checkpoint / "state.json") != capture["state_sha256"]:
        raise ValueError("Working state hash mismatch")
    state = json.loads((checkpoint / "state.json").read_bytes())
    origin = state["origin"]
    verified = read_proof(proof)
    recipe = json.loads((proof / "recipe.json").read_bytes())
    if (
        origin["initial_host_masks"] != [0]
        or origin["initial_directions"] != 0
        or json.loads((proof / "capture.json").read_bytes()) != capture
        or origin["aux"] != [9, 16]
        or recipe["state_sha256"] != capture["state_sha256"]
        or not origin.get("stationarity", True)
        or origin["perturb"] != bool(verified["perturbation_squares"])
    ):
        raise ValueError("Wrong cold checkpoint or reference certificate")
    model = Seven(cache, origin["perturb"])
    masks = np.asarray(
        json.loads((proof / "declared-hosts.json").read_bytes()), dtype=np.uint64
    )
    ids = np.searchsorted(model.hosts, masks)
    if (
        np.any(ids >= len(model.hosts))
        or not np.array_equal(model.hosts[ids], masks)
        or not np.array_equal(masks, np.unique(masks))
        or not np.isin(state["ids"], ids).all()
    ):
        raise ValueError("Invalid declared hosts")
    sources = sorted(inputs.glob("*.json"))
    if not sources:
        raise ValueError("No host distributions in the source directory")
    if global_physical or transport_radius is not None:
        sources = sources[:1]
    declared_ids = ids
    if historical_run is not None:
        # Add earlier laws from this exact primary run. Their support may
        # exceed the priced master, while its column normalizations stay fixed.
        primary = historical_run / "working-masters" / str(capture["round"])
        if (sha(primary / "state.json") != capture.get("source_state_sha256", capture["state_sha256"])
                or json.loads((historical_run / "origin.json").read_bytes()) != origin):
            raise ValueError("Historical laws must come from the same cold primary checkpoint")
        if any(i > capture["round"] for i in historical_rounds):
            raise ValueError("Historical updates must precede or coincide with the captured round")
        earlier = [historical_run / "witnesses" / f"round-{i}.json" for i in historical_rounds]
        more = {h for p in earlier for h, _ in json.loads(p.read_bytes())}
        masks = np.union1d(masks, np.array(sorted(more), dtype=np.uint64))
        ids = np.searchsorted(model.hosts, masks)
        if np.any(ids >= len(model.hosts)) or not np.array_equal(model.hosts[ids], masks):
            raise ValueError("A historical host is absent from the legal catalogue")
        sources = sources + earlier
        if len({p.name for p in sources}) != len(sources):
            raise ValueError("Duplicated host law in the mixture")
    atoms = [read_mass(p, masks) for p in sources]
    if partitions and not cone_rank:
        # Split the reference law into disjoint groups ordered by atom mass.
        # The group masses recover the reference law as a convex combination.
        base = atoms[0]
        order = np.flatnonzero(base)
        order = order[np.argsort(-base[order], kind="stable")]
        for group in np.array_split(order, min(partitions, len(order))):
            atom = np.zeros(len(masks))
            atom[group] = base[group] / sum(base[group])
            atoms.append(atom)
    law = (
        grouped_laws(sources, masks, partitions)
        if cone_rank
        else np.column_stack(atoms)
    )
    operators = model.operators(ids)
    cert = json.loads((proof / "certificate.json").read_bytes())
    host_means = certificate_pairings(model, operators, cert)
    means = host_means @ law
    host_degree, host_density = model.station[ids], model.edge[ids]
    degree, density = host_degree @ law, host_density @ law
    target = float(Fraction(verified["target"]))
    upper = float(Fraction(verified["maximum"]))
    host_slack = (
        target
        - host_density
        - (cert["stationarity"] / cert["den"]) * host_degree
        - host_means.sum(axis=0)
    )
    slack = host_slack @ law
    if out.exists():
        raise ValueError("Use a new output directory")
    out.mkdir(parents=True)
    atomic(
        out / "inputs.json",
        {
            "state_sha256": recipe["state_sha256"],
            "certificate_sha256": verified["sha256"],
            "sources": {p.name: sha(p) for p in sources},
            **({"historical_rounds": list(historical_rounds), "original_hosts": len(declared_ids),
                "recovery_hosts": len(ids)} if historical_run is not None else {}),
            "partitions": partitions,
            "price_hosts": price_hosts,
            "tilt": tilt,
            "global_physical": global_physical,
            **(
                {"initial_transport_radius": transport_radius,
                 "transport_cut_selection": "near-segment eigenvectors and earliest retained-row crossings"}
                if transport_radius is not None
                else {}
            ),
            **({"free_degree_histogram": True} if free_degree_histogram else {}),
            **({"transport_host_budget": transport_host_budget} if transport_host_budget else {}),
            **(
                {
                    "cone_rank": cone_rank,
                    "price_splits": price_splits,
                    **(
                        {"initial_mixture_radius": mixture_radius}
                        if mixture_radius is not None
                        else {}
                    ),
                }
                if cone_rank
                else {}
            ),
        },
    )
    if global_physical:
        # The rows use only mass, degree, published density and signed Gram
        # contributions. No retained-column constraint enters this experiment.
        physical_domain(
            model,
            ids,
            operators,
            law[:, 0],
            np.array([host_degree, host_density - target, host_slack]),
            host_means,
            out,
            iterations,
        )
        return
    directions = Directions(model, state.pop("directions"))
    ref = state["incumbent_checkpoint"]
    scores_path = checkpoint / f".scores-{ref['slot']}.npy"
    if sha(scores_path) != capture["scores_sha256"]:
        raise ValueError("Aggregate scores do not match the captured checkpoint")
    previous = np.load(scores_path, mmap_mode="r")
    cols = np.column_stack(
        (directions.columns(operators), previous[ids] - model.edge[ids])
    )
    norms = np.maximum(
        (abs(cols).max(axis=0) if historical_run is None else abs(cols[np.searchsorted(ids, declared_ids)]).max(axis=0)),
        np.r_[directions.traces, ref["trace"]] / state["trace_limit"],
    )
    if min(norms) <= 0:
        raise ValueError("Invalid retained-column scale")
    host_cuts = -cols.T / norms[:, None]
    del cols, directions
    if cone_rank or transport_radius is not None:
        enclosed = json.loads((proof / "finite-optimum/enclosure.json").read_bytes())
        if (
            enclosed["state_sha256"] != capture["state_sha256"]
            or enclosed["certificate_sha256"] != verified["sha256"]
            or enclosed["declared_sha256"] != sha(proof / "declared-hosts.json")
        ):
            raise ValueError(
                "The finite LP enclosure does not belong to this priced model"
            )
        objectives = (
            target,
            upper,
            float(recipe["working_objective"]),
            float(Fraction(enclosed["finite_optimum_lower"])),
            float(Fraction(enclosed["finite_optimum_upper"])),
        )
        values = np.vstack([host_density - t for t in objectives])
        if transport_radius is not None:
            from degree_transport import refine

            refine(
                model,
                ids,
                operators,
                law[:, 0],
                host_degree,
                host_means,
                values,
                host_slack,
                -host_cuts,
                out,
                iterations,
                transport_radius,
                transport_host_budget,
                free_degree_histogram,
            )
            return
        search_atoms(
            model,
            ids,
            operators,
            law,
            0,
            host_degree,
            host_means,
            values,
            host_slack,
            -host_cuts,
            out,
            iterations,
            cone_rank,
            price_splits,
            mixture_radius,
        )
        return
    cuts = host_cuts @ law
    extra = np.array(
        [
            host_degree,
            host_density - target,
            host_density - upper,
            host_density - recipe["working_objective"],
            host_slack,
        ]
    )
    host_rows = np.vstack((host_cuts, extra, -extra))
    rows = np.vstack((cuts, extra @ law, -(extra @ law)))
    best = np.inf
    available = np.ones(len(ids), dtype=bool)
    additions = []
    for i in range(iterations):
        selected = np.array([], dtype=int)
        tilts = []
        method, cost_error = None, None
        if i == 0:
            weights = np.zeros(law.shape[1])
            weights[0] = 1.0
            predicted = max(0.0, rows[:, 0].max(), abs(means[:, 0]).sum())
        elif price_hosts:
            weights, predicted, prices, method, cost_error = solve_mixture(
                rows, means, price=True
            )
            cost = prices[0] + prices[1] @ host_rows + prices[2] @ host_means
            cheaper = np.flatnonzero(available & (cost < -1e-4))
            selected = cheaper[np.argsort(cost[cheaper], kind="stable")[:price_hosts]]
        else:
            weights, predicted = solve_mixture(rows, means)
        mass = law @ weights
        if i and price_hosts and tilt:
            tilts = cheaper_reweightings(mass, cost)
        modes = eigenmodes(model, operators, mass)
        actual = max(predicted, -modes[0][0])
        if actual < best:
            best = actual
            save_distribution(out / "distribution.json", model.hosts, ids, mass)
            atomic(
                out / "best.json",
                {
                    "iteration": i,
                    "maximum": actual,
                    "minimum_eigenvalue": modes[0][0],
                    "working_cut": max(0.0, max(cuts @ weights)),
                    "host_slack": slack @ weights,
                    "absolute_gram_pairing": abs(means @ weights).sum(),
                    "density": density @ weights,
                    "degree": degree @ weights,
                    "mixing_weights": weights.tolist(),
                    "pricing_history": additions,
                },
            )
        record = {
            "iteration": i,
            "rows": len(rows),
            "atoms": len(weights),
            "predicted": predicted,
            "observed": actual,
            "best": best,
            "minimum_eigenvalue": modes[0][0],
            "priced_hosts": len(selected),
            "reweighted_laws": len(tilts),
            "pricing_method": method,
            "scaled_reduced_cost_error": cost_error,
        }
        print(json.dumps(record), flush=True)
        if actual < 9.8e-8 or (
            i > 0 and not len(selected) and not tilts and actual - predicted < 2e-10
        ):
            break
        if len(selected) or tilts:
            atoms = np.zeros((len(ids), len(selected)))
            atoms[selected, np.arange(len(selected))] = 1.0
            if tilts:
                atoms = np.column_stack((atoms, *tilts))
            law = np.column_stack((law, atoms))
            rows = np.column_stack((rows, host_rows @ atoms))
            means = np.column_stack((means, host_means @ atoms))
            cuts = np.column_stack((cuts, host_cuts @ atoms))
            degree = np.r_[degree, host_degree @ atoms]
            density = np.r_[density, host_density @ atoms]
            slack = np.r_[slack, host_slack @ atoms]
            available[selected] = False
            additions.append(
                {
                    "iteration": i,
                    "host_masks": masks[selected].tolist(),
                    "reweighted_laws": len(tilts),
                }
            )
        new = []
        for value, key, vectors in modes:
            if value >= -predicted - 1e-10:
                break
            spec = model.blocks[key]
            for v in vectors[:, :4].T:
                coeff = model.compress(spec, np.outer(v, v)) * spec["norm"]
                new.append(-(operators[key] @ coeff))
        if new:
            rows = np.vstack((rows, np.asarray(new) @ law))
            host_rows = np.vstack((host_rows, new))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "checkpoint", "proof", "inputs", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument(
        "--transport-radius",
        type=float,
        help="Refine the first law on all declared hosts while preserving its degree histogram.",
    )
    parser.add_argument("--historical-run", type=Path,
                        help="Include host laws from the primary run that produced this checkpoint.")
    parser.add_argument("--historical-rounds", type=int, nargs="+", default=(),
                        help="Primary iterations supplying additional recovery atoms.")
    parser.add_argument("--partitions", type=int, default=0)
    parser.add_argument("--free-degree-histogram", action="store_true",
                        help="Allow transfers between degree classes while preserving total mass and stationarity.")
    parser.add_argument("--transport-host-budget", type=int, default=0,
                        help="Price this many movable hosts per transport step. Zero allows every host.")
    parser.add_argument(
        "--cone-rank",
        type=int,
        default=0,
        help="Use native PSD constraints on the mixture weights and include both finite optimum endpoints.",
    )
    parser.add_argument(
        "--price-splits",
        action="store_true",
        help="Enrich the native PSD mixture using cost-ranked conditional probability laws.",
    )
    parser.add_argument(
        "--mixture-radius",
        type=float,
        help="Initial fraction of the current distribution that a projected SDP step may replace; adapt from the measured full-spectrum line search.",
    )
    parser.add_argument(
        "--price-hosts",
        type=int,
        default=0,
        help="Add up to this many declared host atoms with negative reduced cost per solve.",
    )
    parser.add_argument(
        "--tilt-masses",
        action="store_true",
        help="Also price lower-cost restrictions of the current distribution.",
    )
    parser.add_argument(
        "--physical-domain",
        action="store_true",
        help="Search the full declared probability simplex using only physical residual tests.",
    )
    args = parser.parse_args()
    if (
        args.iterations < 1
        or ((args.historical_run is not None) != bool(args.historical_rounds))
        or (args.historical_rounds and (min(args.historical_rounds) < 0 or args.physical_domain or args.transport_radius is not None))
        or args.transport_host_budget < 0
        or ((args.transport_host_budget or args.free_degree_histogram) and args.transport_radius is None)
        or (
            args.transport_radius is not None
            and (
                not 0 < args.transport_radius <= 0.5
                or args.cone_rank
                or args.physical_domain
                or args.partitions
                or args.price_hosts
            )
        )
        or min(args.partitions, args.price_hosts) < 0
        or (args.tilt_masses and not args.price_hosts)
        or (args.price_splits and not args.cone_rank)
        or (
            args.mixture_radius is not None
            and (not args.cone_rank or not 0 < args.mixture_radius <= 1)
        )
        or (
            args.cone_rank
            and (
                not 2 <= args.cone_rank <= 10
                or not args.partitions
                or args.physical_domain
                or args.price_hosts
            )
        )
    ):
        parser.error(
            "Expected a positive round budget, nonnegative counts, and host pricing when reweighting masses"
        )
    fit(
        args.cache,
        args.checkpoint,
        args.proof,
        args.inputs,
        args.output,
        args.iterations,
        args.partitions,
        args.price_hosts,
        args.tilt_masses,
        args.physical_domain,
        args.cone_rank,
        args.price_splits,
        args.mixture_radius,
        args.transport_radius,
        args.transport_host_budget,
        args.free_degree_histogram,
        args.historical_run,
        args.historical_rounds,
    )
