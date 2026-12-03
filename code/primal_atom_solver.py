"""Minimize measured SDP residuals over mixtures of host distributions and their conditional laws."""

import json

import numpy as np
from refine_priced_witness import all_host_step, eigenmodes, projected_cone, read_mass
from residual_segment import choose_step
from search import atomic, save_distribution


def cheaper_reweightings(mass, costs):
    """Restrict the law to lower-cost hosts, taking a partial mass at each cutoff."""
    order = np.argsort(costs, kind="stable")
    ordered = mass[order]
    prefix = np.cumsum(ordered) - ordered
    result = []
    for fraction in (0.02, 0.1, 0.4, 0.8, 0.98):
        retained = np.minimum(ordered, np.maximum(0.0, fraction - prefix))
        atom = np.zeros_like(mass)
        atom[order] = retained / retained.sum()
        if costs @ atom < -1e-4:
            result.append(atom)
    return result


def grouped_laws(paths, masks, partitions):
    atoms = [read_mass(p, masks) for p in paths]
    whole = len(atoms)
    # Splitting on edge count gives density-changing movements. Rank each
    # density class by probability so rare hosts can enter independently.
    edges = np.bitwise_count(masks)
    for base in atoms[:whole]:
        for count in np.unique(edges[base > 0]):
            support = np.flatnonzero((edges == count) & (base > 0))
            order = support[np.argsort(-base[support], kind="stable")]
            for group in np.array_split(order, min(len(order), partitions)):
                atom = np.zeros(len(masks))
                atom[group] = base[group] / base[group].sum()
                atoms.append(atom)
    return np.column_stack(atoms)


def price_splits(mass, degree, costs):
    """Generate feasible probability atoms after removing constant and degree normals."""
    degree = degree - degree @ mass
    variance = (degree**2) @ mass
    atoms = []
    for cost in costs:
        residual = cost - cost @ mass
        if variance > 0:
            residual = residual - ((residual * degree) @ mass / variance) * degree
        rms = np.sqrt((residual**2) @ mass)
        roundoff = 64 * np.finfo(float).eps * np.sqrt((cost**2) @ mass)
        if rms > max(1e-15, roundoff):
            atoms.extend(cheaper_reweightings(mass, residual / rms))
    return np.column_stack(atoms) if atoms else np.empty((len(mass), 0))


def feasible_weights(trial, degrees):
    """Project onto the simplex and restore zero mean degree by a one-atom mixture."""
    if not np.isfinite(trial).all() or not np.isfinite(degrees).all():
        raise ArithmeticError("Nonfinite proposed probabilities or degree row")
    descending = np.sort(trial)[::-1]
    shifts = (np.cumsum(descending) - 1) / np.arange(1, len(trial) + 1)
    active = np.flatnonzero(descending > shifts)
    if not len(active):
        raise ArithmeticError("No finite probability simplex projection")
    result = np.maximum(0.0, trial - shifts[active[-1]])
    result /= result.sum()
    mean = degrees @ result
    if mean:
        anchor = np.argmin(degrees) if mean > 0 else np.argmax(degrees)
        if mean * degrees[anchor] > 0:
            raise ArithmeticError("No stationary mixture exists on these atoms")
        fraction = mean / (mean - degrees[anchor])
        result *= 1 - fraction
        result[anchor] += fraction
    if result.min() < 0 or max(abs(result.sum() - 1), abs(degrees @ result)) > 1e-12:
        raise ArithmeticError("The probability repair missed an affine constraint")
    return result


def search_atoms(
    model,
    ids,
    operators,
    laws,
    initial,
    degree,
    pair,
    values,
    slack,
    working,
    out,
    rounds,
    rank,
    price_atoms,
    initial_radius=None,
):
    affine = np.vstack((np.ones(len(ids)), degree))
    host_tests = np.vstack((working, values, -values, slack, -slack))
    tests = host_tests @ laws
    small_pair, small_affine = pair @ laws, affine @ laws
    weights = np.zeros(laws.shape[1])
    weights[initial] = 1
    if abs(degree @ laws[:, initial]) > 1e-12:
        raise ValueError("Initial donor must satisfy degree stationarity")
    center = laws[:, initial].copy()
    last_endpoint = []
    ray_rows = []
    full_rays = []
    segment = None
    radius = initial_radius
    for epoch in range(rounds + 1):
        modes = eigenmodes(model, operators, center)
        components = {
            "negative_eigenvalue": max(0.0, -modes[0][0]),
            "degree": abs(degree @ center),
            "density_gap": max(abs(values @ center)),
            "average_slack": abs(slack @ center),
            "absolute_block_pairings": abs(pair @ center).sum(),
        }
        if len(working):
            components["retained_column"] = max(0.0, -min(working @ center))
        actual = max(components.values())
        if segment is not None and abs(actual - segment["upper"]) > 2e-12:
            raise ArithmeticError(
                "Full physical residual disagrees with the line search"
            )
        rec = {"epoch": epoch, "physical_residual": actual, "components": components}
        if len(working):
            rec["joint_residual"] = rec.pop("physical_residual")
        if segment is not None:
            rec["segment"] = segment
        print(json.dumps(rec), flush=True)
        save_distribution(out / "distribution.json", model.hosts, ids, center)
        atomic(out / "best.json", rec)
        if actual < 9.8e-8 or epoch == rounds:
            break
        if price_atoms:
            costs = [
                np.sign(pair @ center) @ pair,
                np.sign(values[0] @ center) * values[0],
                slack,
            ]
            if len(working):
                costs.append(-working[np.argmin(working @ center)])
            for _, key, vectors in modes[:2]:
                spec = model.blocks[key]
                v = vectors[:, 0]
                costs.append(
                    -(
                        operators[key]
                        @ (model.compress(spec, np.outer(v, v)) * spec["norm"])
                    )
                )
            moved = segment is None or segment["fraction"] > 0
            added = (
                price_splits(center, degree, costs)
                if moved
                else np.empty((len(center), 0))
            )
            if added.shape[1]:
                laws = np.column_stack((laws, added))
                weights = np.r_[weights, np.zeros(added.shape[1])]
                tests = np.column_stack((tests, host_tests @ added))
                small_affine = np.column_stack((small_affine, affine @ added))
                small_pair = np.column_stack((small_pair, pair @ added))
                if full_rays:
                    ray_rows = list(
                        np.column_stack((ray_rows, np.asarray(full_rays) @ added))
                    )
        cones = []
        for spectrum in (modes, last_endpoint):
            for value, key, vec in spectrum[:8]:
                if value >= -5e-8:
                    break
                movement, identity = projected_cone(
                    model, operators, key, vec[:, :rank], center
                )
                reduced = movement @ laws
                cones.append((reduced, identity))
                ray_rows.extend(reduced[identity > 0])
                if price_atoms:
                    full_rays.extend(movement[identity > 0])
        rows = np.vstack((tests, *ray_rows))
        proposal = all_host_step(
            weights,
            np.full(len(weights), radius if radius is not None else 1.0),
            small_affine,
            rows,
            small_pair,
            max(actual, 1e-7),
            cones,
            eliminate_equalities=radius is not None,
            simplex_box=radius is not None,
        )
        raw_proposal = proposal
        if radius is None:
            proposal = feasible_weights(raw_proposal, small_affine[1])
        else:
            full_step = weights + (raw_proposal - weights) / radius
            repaired = feasible_weights(full_step, small_affine[1])
            proposal = (1 - radius) * weights + radius * repaired
        endpoint = laws @ proposal
        last_endpoint = eigenmodes(model, operators, endpoint)
        step, segment = choose_step(
            model,
            operators,
            center,
            endpoint,
            working,
            affine,
            np.array([1.0, 0.0]),
            pair,
            slack,
            density_tests=values,
        )
        segment["probability_repair_l1"] = float(abs(raw_proposal - proposal).sum())
        if radius is not None:
            segment["mixture_radius"] = radius
            radius = float(np.clip(radius * np.clip(2 * step, 0.25, 2.0), 1e-5, 1.0))
            segment["next_mixture_radius"] = radius
        if price_atoms:
            segment["added_probability_atoms"] = added.shape[1]
            segment["total_probability_atoms"] = len(weights)
        weights = (1 - step) * weights + step * proposal
        center = laws @ weights
