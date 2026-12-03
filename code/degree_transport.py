"""Refine a primal law by bounded probability transfers within equal-degree host classes."""

import json

import numpy as np
from refine_priced_witness import eigenmodes
from residual_segment import choose_step
from scipy import sparse
from scipy.optimize import linprog
from search import atomic, save_distribution


def price_movements(objective, rows, rhs, equality, bounds, source, budget):
    n = len(source)
    # Omitted movements are fixed to zero, including those on hosts with zero mass.
    # Their reduced costs price both signs, subject to their probability bounds.
    limit = min(budget or n, n)
    batch = min(128, max(1, limit // 3))
    selected = (
        np.arange(n) if not budget else np.argsort(-source, kind="stable")[:batch]
    )
    solves = 0
    while True:
        active = np.r_[selected, np.arange(n, len(objective))]
        columns = active if budget else slice(None)
        solution = linprog(
            objective[active],
            A_ub=rows[:, columns],
            b_ub=rhs,
            A_eq=equality[:, columns],
            b_eq=np.zeros(equality.shape[0]),
            bounds=[bounds[i] for i in active],
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        if not solution.success:
            raise ArithmeticError(
                f"Degree-preserving minimax LP failed: {solution.message}"
            )
        solves += 1
        missing = np.setdiff1d(np.arange(n), selected)
        reduced = -(
            rows[:, missing].T @ solution.ineqlin.marginals
            + equality[:, missing].T @ solution.eqlin.marginals
        )
        lower = np.array([bounds[j][0] for j in missing])
        opportunity = np.maximum(-reduced, -reduced * lower)
        gap = np.maximum(opportunity, 0).sum()
        if len(selected) >= limit or gap < 1e-5:
            movement = np.zeros(n)
            movement[selected] = solution.x[: len(selected)]
            return (
                movement,
                solution.fun,
                {
                    "adjustable_hosts": len(selected),
                    "host_pricing_solves": solves,
                    "linear_pricing_gap": float(gap * 1e-7),
                },
            )
        order = np.argsort(-opportunity, kind="stable")
        count = min(batch, limit - len(selected), np.count_nonzero(opportunity > 0))
        if count == 0:
            raise ArithmeticError("Positive pricing gap with no improving column")
        selected = np.union1d(selected, missing[order[:count]])


def transport(center, degree, tests, pair, radius, host_budget=0, free_histogram=False):
    # The combinatorial degree coefficient is always an integer multiple of 1/210.
    lattice = np.rint(210 * degree).astype(np.int32)
    if np.max(abs(degree - lattice / 210)) > 1e-13:
        raise ValueError("The host degree coefficients are off their exact lattice")
    _, group = np.unique(lattice, return_inverse=True)
    if free_histogram:
        group = np.zeros_like(group)
    totals = np.bincount(group, weights=center)
    live = totals[group] > 0
    source, group = center[live], group[live]
    labels, group = np.unique(group, return_inverse=True)
    totals = totals[labels]
    n, count = len(source), len(pair)
    capacities = radius * (source + totals[group] / np.bincount(group)[group])
    equality = sparse.coo_matrix(
        (capacities, (group, np.arange(n))), shape=(len(totals), n)
    ).tocsr()
    host_degrees = degree[live]
    variable_degree = free_histogram and np.ptp(host_degrees) > 0
    if variable_degree:
        equality = sparse.vstack((equality, sparse.csr_matrix(capacities * host_degrees)))
    scale = np.asarray(abs(equality).max(axis=1).toarray()).ravel()
    equality = sparse.hstack(
        (
            sparse.diags(1 / scale) @ equality,
            sparse.csr_matrix((equality.shape[0], count + 1)),
        )
    )
    unit = 1e-7

    def movements(rows):
        local = rows[:, live]
        # Subtract any constant on each degree class before scaling a row.
        # The coefficient of this constant is exactly zero for a legal transfer.
        means = np.vstack(
            [np.bincount(group, weights=row * source) / totals for row in local]
        )
        return (local - means[:, group]) * (capacities / unit)

    offset = tests @ center
    gram = pair @ center
    constraints = np.block(
        [
            [
                movements(tests),
                -np.ones((len(tests), 1)),
                np.zeros((len(tests), count)),
            ],
            [movements(pair), np.zeros((count, 1)), -np.eye(count)],
            [-movements(pair), np.zeros((count, 1)), -np.eye(count)],
            [np.zeros((1, n)), np.array([[-1.0]]), np.ones((1, count))],
        ]
    )
    rhs = np.r_[-offset / unit, -gram / unit, gram / unit, 0.0]
    row_scale = np.maximum(1.0, abs(constraints).max(axis=1))
    bounds = list(zip(np.maximum(-1.0, -source / capacities), np.ones(n), strict=True))
    movement, optimum, pricing = price_movements(
        np.r_[np.zeros(n), 1.0, np.zeros(count)],
        constraints / row_scale[:, None],
        rhs / row_scale,
        equality,
        bounds + [(0, None)] * (count + 1),
        source,
        host_budget,
    )
    raw = source + movement * capacities
    repaired = np.maximum(raw, 0.0)
    repair_mass = np.bincount(group, weights=repaired)
    if np.any(repair_mass <= 0):
        raise ArithmeticError("A positive degree class lost its entire mass")
    repaired *= (totals / repair_mass)[group]
    if variable_degree:
        # Repair the second global equality after clipping tiny LP errors.
        # Move between two positive hosts with different degrees to preserve mass.
        moment_error = host_degrees @ (repaired - source)
        if moment_error:
            donor = int(np.argmax(repaired * np.abs(host_degrees - host_degrees @ source)))
            other = int(np.argmax(repaired * np.abs(host_degrees - host_degrees[donor])))
            if host_degrees[other] == host_degrees[donor]:
                if abs(moment_error) > 1e-13:
                    raise ArithmeticError("No degree-changing repair pair on the support")
            else:
                amount = moment_error / (host_degrees[donor] - host_degrees[other])
                repaired[donor] -= amount
                repaired[other] += amount
        if repaired.min() < 0:
            raise ArithmeticError("The degree repair exceeded the available mass")
    result = np.zeros_like(center)
    result[live] = repaired
    error = np.max(abs(np.bincount(group, weights=repaired) - totals))
    if error > 1e-12 or np.max(abs(degree @ (result - center))) > 1e-12:
        raise ArithmeticError("A proposed step changes the degree histogram")
    return result, {
        "relaxed_residual": float(optimum * unit),
        "probability_repair_l1": float(abs(raw - repaired).sum()),
        "degree_classes": len(np.unique(lattice[live])),
        **({"free_histogram": True} if free_histogram else {}),
        "live_hosts": n,
        **(pricing if host_budget else {}),
    }


def price(model, operators, law, working, budget):
    modes = eigenmodes(model, operators, law)
    rows = []
    for minimum, key, vectors in modes[:8]:
        if minimum >= -2e-8:
            break
        spec = model.blocks[key]
        for v in vectors[:, :4].T:
            coeff = model.compress(spec, np.outer(v, v)) * spec["norm"]
            rows.append(-(operators[key] @ coeff))
    worst = np.argsort(working @ law)[:budget]
    return rows, worst, modes[0][0]


def crossing_cuts(working, start, end, level, known, limit):
    """Select the first omitted retained rows that reach the current residual."""
    initial = -(working @ start)
    slope = -(working @ (end - start))
    eligible = (slope > 0) & (initial + slope >= level)
    eligible[known] = False
    ids = np.flatnonzero(eligible)
    times = np.maximum(0, level - initial[ids]) / slope[ids]
    return ids[np.argsort(times, kind="stable")[:limit]]


def refine(
    model,
    ids,
    ops,
    seed,
    degree,
    pair,
    density,
    slack,
    working,
    out,
    rounds,
    radius,
    host_budget=0,
    free_histogram=False,
):
    center = seed.copy()
    affine = np.vstack((np.ones(len(center)), degree))
    if (
        abs(degree @ center) > 1e-12
        or abs(center.sum() - 1) > 1e-12
        or center.min() < 0
    ):
        raise ValueError("Start with a degree-stationary probability law")
    scalar = np.vstack((density, -density, slack, -slack))
    oldest = []
    segment = None
    for epoch in range(rounds + 1):
        rays, indices, minimum = price(model, ops, center, working, 64)
        components = {
            "negative_eigenvalue": max(0.0, -minimum),
            "retained_column": max(0.0, -min(working @ center)),
            "density_gap": max(abs(density @ center)),
            "average_slack": abs(slack @ center),
            "absolute_block_pairings": abs(pair @ center).sum(),
        }
        worst = max(components.values())
        if segment is not None and abs(worst - segment["upper"]) > 2e-12:
            raise ArithmeticError(
                "The full residual differs from the measured line search"
            )
        record = {"epoch": epoch, "joint_residual": worst, "components": components}
        if segment is not None:
            record["segment"] = segment
        print(json.dumps(record), flush=True)
        save_distribution(out / "distribution.json", model.hosts, ids, center)
        atomic(out / "best.json", record)
        if worst < 9.8e-8 or epoch == rounds:
            return
        old_rays = [z for batch in oldest for z in batch]
        max_inner = 8 if free_histogram else 3
        for inner in range(max_inner):
            tests = np.vstack((scalar, -working[indices], *old_rays, *rays))
            trial, stats = transport(center, degree, tests, pair, radius, host_budget, free_histogram)
            t, segment = choose_step(
                model,
                ops,
                center,
                trial,
                working,
                affine,
                np.array([1.0, 0.0]),
                pair,
                slack,
                density_tests=density,
            )
            if t >= 0.25 or inner + 1 == max_inner:
                break
            # A remote trial can violate different eigenvectors and host cuts
            # from the ones limiting a short, improving segment.
            probe = center + min(1.0, max(4*t, 1e-5)) * (trial - center)
            new, more_indices, _ = price(model, ops, probe, working, 48)
            rays.extend(new)
            first = crossing_cuts(working, center, trial, worst, indices, 48)
            indices = np.unique(np.r_[indices, more_indices, first])
        segment.update(stats, movement_radius=radius, inner_solves=inner + 1)
        radius = float(np.clip(radius * np.clip(2 * t, 0.35, 2.0), 1e-6, 0.5))
        oldest = (oldest + [rays])[-3:]
        center = (1 - t) * center + t * trial
