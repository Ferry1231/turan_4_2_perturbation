"""Recover a host distribution for a priced, cold-start working SDP."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from time import monotonic

import mosek
import numpy as np
from scipy import sparse
from scipy.linalg import eigh, qr

from audit_working_master import sha
from search import Directions, Incumbent, Seven, atomic, block_pairing_rows, save_distribution


def read_mass(path, masks):
    rows = json.loads(path.read_bytes())
    hosts = np.array([h for h, _ in rows], dtype=np.uint64)
    indices = np.searchsorted(masks, hosts)
    if (len(indices) != len(np.unique(indices)) or np.any(indices >= len(masks))
            or not np.array_equal(masks[indices], hosts)):
        raise ValueError("A distribution contains an undeclared or repeated host")
    weights = np.array([float(Fraction(w)) for _, w in rows])
    if not np.isfinite(weights).all() or min(weights) < -1e-7 or abs(weights.sum() - 1) > 2e-6:
        raise ValueError("Expected approximate nonnegative unit mass")
    mass = np.zeros(len(masks))
    mass[indices] = np.maximum(0, weights)
    return mass / mass.sum()


def eigenmodes(model, operators, mass):
    modes = []
    for key, spec in model.blocks.items():
        moments = operators[key].T @ mass
        matrix = (moments * spec["norm"] / spec["sizes"])[spec["inv"]]
        values, vectors = eigh(matrix, subset_by_index=(0, min(9, len(matrix) - 1)),
                               driver="evr", check_finite=False)
        modes.append((values[0], key, vectors))
    return sorted(modes, key=lambda item: item[0])


def projected_cone(model, operators, key, vectors, center):
    spec = model.blocks[key]
    rank = vectors.shape[1]
    # MOSEK's svec uses the lower triangle in column order with scaled off-diagonals.
    entries = [(i, j) for j in range(rank) for i in range(j, rank)]
    identity = np.array([float(i == j) for i, j in entries])
    coefficients = []
    for i, j in entries:
        pair = model.compress(spec, np.outer(vectors[:, i], vectors[:, j]))
        coefficients.append(pair * spec["norm"] * (1 if i == j else np.sqrt(2)))
    rows = (operators[key] @ np.column_stack(coefficients)).T
    orbit = (operators[key].T @ center) * spec["norm"] / spec["sizes"]
    projected = vectors.T @ orbit[spec["inv"]] @ vectors
    expected = np.array([projected[i, j] * (1 if i == j else np.sqrt(2)) for i, j in entries])
    if np.max(abs(rows @ center - expected)) > 2e-12:
        raise ArithmeticError("The projected cone disagrees with the physical moment matrix")
    return rows, identity


def enrich_cone_basis(previous, incoming, limit, moment):
    """Keep the new negative eigenspace and supplement it with independent older modes."""
    if previous is None:
        return incoming
    residual = previous - incoming @ (incoming.T @ previous)
    remaining, singular, _ = np.linalg.svd(residual, full_matrices=False)
    remaining = remaining[:, singular > 1e-6]
    # Reorthogonalize after dropping the nearly dependent residuals.
    if remaining.shape[1]:
        remaining -= incoming @ (incoming.T @ remaining)
        remaining = np.linalg.qr(remaining, mode="reduced")[0]
    room = limit - incoming.shape[1]
    if remaining.shape[1] > room:
        if room:
            restriction = remaining.T @ moment @ remaining
            _, most_negative = np.linalg.eigh((restriction + restriction.T) / 2)
            remaining = remaining @ most_negative[:, :room]
        else:
            remaining = remaining[:, :0]
    basis = np.column_stack((incoming, remaining))
    if np.max(abs(basis.T @ basis - np.eye(basis.shape[1]))) > 1e-8:
        raise ArithmeticError("Loss of orthogonality in projected cone basis")
    return basis


def update_cone_bundle(model, operators, point, modes, rank, limit, bases, projections):
    for _, key, vectors in modes:
        block = model.blocks[key]
        coeff = (operators[key].T @ point) * block["norm"] / block["sizes"]
        moment = coeff[block["inv"]]
        basis = enrich_cone_basis(bases.get(key), vectors[:, :rank], limit, moment)
        bases[key] = basis
        projections[key] = projected_cone(model, operators, key, basis, point)


def degree_kernel_rows(model, operators, lift=True):
    """Rows of Mv for the difference of the two conditional vertex degrees."""
    rows = []
    keys = [(2,4,0,False)]
    if lift:
        keys.extend([(3,5,0,False),(3,5,1,False)])
    for k in keys:
        b = model.blocks[k]
        s, size = k[:2]
        triples = list(combinations(range(size),3))
        i, j = [triples.index((r,s,s+1)) for r in (0,1)]
        flags = np.asarray(b["flags"])
        v = ((flags >> i) & 1) - ((flags >> j) & 1)
        v = v / np.linalg.norm(v)
        # Accumulate Mv directly in the orbit coordinates of the whole block.
        orbit = b["inv"]
        flag, private = np.nonzero(np.broadcast_to(v != 0, orbit.shape))
        index = orbit[flag,private]
        coeff = sparse.coo_matrix((v[private]*b["norm"]/b["sizes"][index], (index,flag)),
                                  shape=(len(b["sizes"]),len(v))).tocsr()
        rows.append((operators[k] @ coeff).T.toarray())
    return np.vstack(rows)


def project_kernel(center, moments, target, kernel):
    """Find a nearby probability measure on the face forced by stationarity."""
    equations = np.vstack((moments, kernel))
    required = np.r_[target, np.zeros(len(kernel))]
    width = .005*np.sqrt(np.maximum(center, 1e-8))
    affine = equations * width
    sizes = abs(affine).max(axis=1)
    nonzero = sizes > 0
    if np.any((~nonzero) & (required != 0)):
        raise ValueError("Inconsistent zero moment row")
    normalized = affine[nonzero] / sizes[nonzero,None]
    _, r, pivots = qr(normalized.T, mode="economic", pivoting=True)
    rank = np.count_nonzero(abs(np.diag(r)) > 1e-11*abs(r[0,0]))
    selected = np.flatnonzero(nonzero)[pivots[:rank]]
    if np.max(abs(equations @ center - required)) < 5e-13:
        return center.copy(), equations[selected], required[selected], rank
    with mosek.Task() as task:
        n = len(center)
        task.putintparam(mosek.iparam.num_threads,3)
        for param in (mosek.dparam.intpnt_qo_tol_pfeas, mosek.dparam.intpnt_qo_tol_dfeas,
                      mosek.dparam.intpnt_qo_tol_rel_gap):
            task.putdouparam(param, 1e-12)
        task.appendvars(n)
        task.putvarboundslice(0,n,[mosek.boundkey.lo]*n,-center/width,np.zeros(n))
        indices = np.arange(n,dtype=np.int32)
        task.putqobj(indices,indices,np.ones(n))
        rhs = required[selected]-equations[selected] @ center
        append_rows(task,affine[selected]/sizes[selected,None],rhs/sizes[selected],mosek.boundkey.fx)
        stop = task.optimize()
        status = task.getsolsta(mosek.soltype.itr)
        if status not in (mosek.solsta.optimal,mosek.solsta.unknown):
            raise ArithmeticError(f"Degree-kernel projection failed: {stop}, {status}")
        y = center + width*np.array(task.getxx(mosek.soltype.itr))
    y = np.maximum(y,0)
    y /= y.sum()
    # Restore the equalities on the positive support after clipping the QP
    # output. Relative corrections preserve nonnegativity at tiny masses.
    system = equations[selected] / sizes[selected,None]
    for _ in range(3):
        error = required[selected] - equations[selected] @ y
        if np.max(abs(error)) < 5e-13:
            break
        relative = np.linalg.lstsq(system*y, error/sizes[selected], rcond=1e-12)[0]
        y += min(1., .5/max(.5, -min(relative))) * y * relative
    err = np.max(abs(equations @ y-required))
    if not np.isfinite(err) or err > 1e-10:
        raise ArithmeticError(f"Projection did not reproduce the full unscaled equations: {err}")
    return y, equations[selected], required[selected], rank


def append_rows(task, matrix, rhs, side):
    rows = sparse.csr_matrix(matrix)
    start = task.getnumcon()
    count = rows.shape[0]
    task.appendcons(count)
    ptr = rows.indptr.astype(np.int64)
    task.putarowslice(start, start + count, ptr[:-1], ptr[1:], rows.indices, rows.data)
    task.putconboundslice(start, start + count, [side] * count, rhs, rhs)


def append_cone(task, movement, shift, constant):
    # The residual variable follows the movement variables. Pairing epigraphs,
    # when present, have zero coefficients in this semidefinite constraint.
    affine = np.column_stack((movement, shift))
    divisor = max(1e-10, np.max(abs(affine)), np.max(abs(constant)))
    rows = sparse.csr_matrix(affine / divisor)
    start, size = task.getnumafe(), len(shift)
    task.appendafes(size)
    ptr = rows.indptr.astype(np.int64)
    task.putafefrowlist(np.arange(start, start + size, dtype=np.int64),
                        np.diff(ptr).astype(np.int32), ptr[:-1], rows.indices, rows.data)
    task.putafegslice(start, start + size, constant / divisor)
    task.appendaccseq(task.appendsvecpsdconedomain(size), start, None)
    return divisor


def optimize_step(center, basis, linear_rows, cones, radius, scale, pairings=None):
    width = basis.shape[1]
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 3)
        if not cones:
            task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        for param in (mosek.dparam.intpnt_co_tol_pfeas, mosek.dparam.intpnt_co_tol_dfeas,
                      mosek.dparam.intpnt_co_tol_rel_gap):
            task.putdouparam(param, 1e-10)
        task.appendvars(width + 1)
        task.putvarboundsliceconst(0, width, mosek.boundkey.ra, -10.0, 10.0)
        task.putvarbound(width, mosek.boundkey.lo, 0.0, 0.0)
        task.putcj(width, 1.0)
        adjustable = np.unique(basis.nonzero()[0])
        movement = sparse.hstack((basis[adjustable].multiply((1 / radius[adjustable])[:, None]),
                                  sparse.csr_matrix((len(adjustable), 1))))
        append_rows(task, movement, -np.minimum(center[adjustable] / radius[adjustable], 1), mosek.boundkey.lo)
        append_rows(task, movement, np.ones(len(adjustable)), mosek.boundkey.up)
        data = np.column_stack((linear_rows @ basis, np.full(len(linear_rows), scale)))
        constants = linear_rows @ center
        divisors = np.maximum(np.max(abs(data), axis=1), abs(constants))
        append_rows(task, data / divisors[:, None], -constants / divisors, mosek.boundkey.lo)
        cone_scales = []
        for host_rows, identity in cones:
            cone_scales.append(append_cone(task, host_rows @ basis, identity*scale, host_rows @ center))
        if pairings is not None:
            # Scaled nonnegative variables bound |<G_b,M_b>| for every block.
            # Their sum shares the same residual bound as the cuts and cones.
            count = len(pairings)
            task.appendvars(count)
            task.putvarboundsliceconst(width + 1, width + 1 + count, mosek.boundkey.lo, 0., 0.)
            signed = np.vstack((pairings, -pairings))
            affine = signed @ basis
            offset = signed @ center
            diagonals = np.vstack((np.eye(count), np.eye(count))) * scale
            bounds = np.column_stack((affine, np.zeros(2 * count), diagonals))
            pairing_scales = np.maximum(np.max(abs(bounds), axis=1), abs(offset))
            pairing_start = task.getnumcon()
            append_rows(task, bounds / pairing_scales[:, None], -offset / pairing_scales, mosek.boundkey.lo)
            total = np.r_[np.zeros(width), 1., -np.ones(count)][None, :]
            append_rows(task, total, np.zeros(1), mosek.boundkey.lo)
        ret = task.optimize()
        solution = mosek.soltype.itr
        status = task.getsolsta(solution)
        if status not in (mosek.solsta.optimal, mosek.solsta.unknown):
            raise ArithmeticError(f"Projected SDP failed: {ret}, {status}")
        x = np.array(task.getxx(solution))
        if not np.isfinite(x).all():
            raise ArithmeticError("Nonfinite proposed step")
        duals = np.array(task.gety(solution))
        first = 2 * len(adjustable)
        multipliers = duals[first:first + len(linear_rows)] / divisors
        gradient = linear_rows.T @ multipliers
        if pairings is not None:
            gradient += signed.T @ (duals[pairing_start:pairing_start + len(signed)] / pairing_scales)
        for i, (rows, _) in enumerate(cones):
            gradient += rows.T @ (np.array(task.getaccdoty(solution, i)) / cone_scales[i])
    return center + basis @ x[:width], gradient


def price_host_movement(gradient, center, radius, moments):
    """Maximize the reduced gradient over the full host box at fixed affine moments."""
    # Write the change as radius * x. Scaling the three equalities separately
    # avoids losing the density or stationarity row to the LP feasibility tolerance.
    affine = moments * radius
    sizes = np.abs(affine).max(axis=1)
    if np.any(sizes == 0):
        raise ValueError("Expected three nonzero affine rows")
    profit = gradient * radius
    largest = max(abs(profit))
    if largest == 0:
        return np.zeros_like(center)
    n = len(center)
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 1)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.free_simplex)
        task.appendvars(n)
        task.putvarboundslice(0, n, [mosek.boundkey.ra]*n, -np.minimum(1., center / radius), np.ones(n))
        task.putcslice(0, n, -profit / largest)
        append_rows(task, affine / sizes[:, None], np.zeros(3), mosek.boundkey.fx)
        code = task.optimize()
        if task.getsolsta(mosek.soltype.bas) != mosek.solsta.optimal:
            raise ArithmeticError(f"Full-host direction pricing failed: {code}")
        step = np.array(task.getxx(mosek.soltype.bas)) * radius
    if np.max(abs(moments @ step)) > 1e-11 or np.min(center + step) < -1e-11:
        raise ArithmeticError("Priced movement violates an affine or probability constraint")
    return step


def all_host_step(center, radius, moments, rows, pairings, scale, cones=(), eliminate_equalities=False,
                  simplex_box=False):
    """Solve the linearized residual problem on every declared host, with box bounds."""
    n = len(center)
    count = len(pairings)
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 3)
        if not cones:
            task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        task.putdouparam(mosek.dparam.intpnt_tol_pfeas, 1e-10)
        task.putdouparam(mosek.dparam.intpnt_tol_dfeas, 1e-10)
        if cones:
            for key in (mosek.dparam.intpnt_co_tol_pfeas, mosek.dparam.intpnt_co_tol_dfeas,
                        mosek.dparam.intpnt_co_tol_rel_gap):
                task.putdouparam(key, 1e-10)
        task.appendvars(n+1+count)
        # On a probability simplex, z in [-center, 1-center] with sum(z)=0
        # means center+z is another law. A common radius r therefore limits
        # the proposal to (1-r)*center + r*(center+z).
        lower, upper = (-center, 1-center) if simplex_box else (-np.minimum(1., center/radius), np.ones(n))
        task.putvarboundslice(0, n, [mosek.boundkey.ra]*n, lower, upper)
        task.putvarboundsliceconst(n, n+1+count, mosek.boundkey.lo, 0., 0.)
        task.putcj(n, 1.)
        affine = moments * radius
        affine /= np.abs(affine).max(axis=1)[:, None]
        append_rows(task, affine, np.zeros(len(moments)), mosek.boundkey.fx)
        null_normals = qr(affine.T,mode="economic")[0] if eliminate_equalities else None
        def variation(functionals):
            movement = functionals * radius
            if null_normals is not None:
                # Every step is perpendicular to these normals. Remove large
                # degree contributions from its coefficients before row scaling.
                movement -= (movement @ null_normals) @ null_normals.T
            return movement
        # The input Rayleigh rows and scaled working cuts are lower inequalities.
        directions = np.column_stack((variation(rows), np.full(len(rows), scale)))
        means = rows @ center
        divisors = np.maximum(np.abs(directions).max(axis=1), abs(means))
        append_rows(task, directions / divisors[:, None], -means / divisors, mosek.boundkey.lo)
        signed = np.vstack((pairings, -pairings))
        sides = np.vstack((np.eye(count), np.eye(count)))
        directions = np.column_stack((variation(signed), np.zeros(2*count), scale*sides))
        means = signed @ center
        divisors = np.maximum(np.abs(directions).max(axis=1), abs(means))
        append_rows(task, directions / divisors[:, None], -means / divisors, mosek.boundkey.lo)
        append_rows(task, np.r_[np.zeros(n), 1., -np.ones(count)][None, :], np.zeros(1), mosek.boundkey.lo)
        for cone_rows, identity in cones:
            append_cone(task, variation(cone_rows), identity * scale, cone_rows @ center)
        code = task.optimize()
        if task.getsolsta(mosek.soltype.itr) not in (mosek.solsta.optimal, mosek.solsta.unknown):
            raise ArithmeticError(f"Full-host residual LP failed: {code}")
        x = np.array(task.getxx(mosek.soltype.itr))
        if not np.isfinite(x).all():
            raise ArithmeticError("Nonfinite full-host step")
        return center + x[:n]*radius


def refine(cache, checkpoint, pricing, out, seed, history, rounds, certified_dual=None, atom_budget=None,
           collective_pricing=False, row_budget=None, optimize_density=False, cone_rank=0, degree_face=False,
           priced_hosts=None, separate_endpoint=False, bundle_rank=0, line_search=False,
           adaptive_radius=False):
    if adaptive_radius and not line_search:
        raise ValueError("Adapting the movement box requires a measured line search")
    if line_search and row_budget is None:
        raise ValueError("Full residual line search requires full-host pricing")
    if bundle_rank and (not separate_endpoint or not cone_rank < bundle_rank <= 24):
        raise ValueError("A joint projected cone requires endpoint separation and a larger combined rank up to 24")
    if separate_endpoint and not cone_rank:
        raise ValueError("Endpoint separation requires projected PSD cones")
    if atom_budget is not None and atom_budget < 4:
        raise ValueError("The atom budget must allow at least four free host weights")
    if degree_face and row_budget is None:
        raise ValueError("Degree-kernel projection requires full-host pricing")
    if priced_hosts is not None and row_budget is None:
        raise ValueError("Catalogue host pricing requires a full-host residual step")
    if cone_rank and (not 2 <= cone_rank <= 10 or row_budget is None):
        raise ValueError("Full-host projected cones require a row budget and rank from two to ten")
    if optimize_density and (row_budget is None or certified_dual is None):
        raise ValueError("Density optimization requires full-host pricing with a checked dual")
    state = json.loads((checkpoint / "state.json").read_bytes())
    recipe = json.loads((pricing / "recipe.json").read_bytes())
    origin = state["origin"]
    if (sha(checkpoint / "state.json") != recipe["state_sha256"]
            or origin["initial_host_masks"] != [0] or origin["initial_directions"] != 0
            or not origin.get("stationarity", True)):
        raise ValueError("Expected the cold degree-stationary model bound to this pricing run")
    model = Seven(cache, origin["perturb"])
    masks = np.array(json.loads((pricing / "declared-hosts.json").read_bytes()), dtype=np.uint64)
    ids = np.searchsorted(model.hosts, masks)
    if (np.any(ids >= len(model.hosts)) or not np.array_equal(model.hosts[ids], masks)
            or not np.array_equal(masks, np.unique(masks)) or not np.isin(state["ids"], ids).all()):
        raise ValueError("Invalid working host set")
    operators = model.operators(ids)
    pairing = None
    binding = {}
    if certified_dual is not None:
        from compare import read_proof
        proof = read_proof(certified_dual)
        candidate = certified_dual / "candidate.json"
        provenance = json.loads((certified_dual / "provenance.json").read_bytes())
        if (sha(candidate) != provenance["source_sha256"]
                or sha(pricing / "recipe.json") != sha(certified_dual / "recipe.json")
                or sha(pricing / "declared-hosts.json") != sha(certified_dual / "declared-hosts.json")):
            raise ValueError("The certified dual does not belong to this pricing run")
        incumbent = Incumbent(model, candidate)
        pairing = block_pairing_rows(model, incumbent, ids, operators)
        full_upper = incumbent.scores.max()
        slack = full_upper - incumbent.scores[ids]
        if abs(full_upper - recipe["working_objective"]) >= 1e-7:
            raise ValueError("The priced objective and expanded host maximum disagree")
        binding = dict(candidate_sha256=provenance["source_sha256"], certificate_sha256=proof["sha256"])
        del incumbent
    directions = Directions(model, state.pop("directions"))
    ref = state["incumbent_checkpoint"]
    scores = np.load(checkpoint / f".scores-{ref['slot']}.npy")
    cols = np.column_stack((directions.columns(operators), scores[ids] - model.edge[ids]))
    traces = np.r_[directions.traces, ref["trace"]] / state["trace_limit"]
    norms = np.maximum(abs(cols).max(axis=0), traces)
    cuts = (cols / np.where(norms > 0, norms, 1)).T.copy()
    working_count = len(cuts)
    del cols
    original = pricing / "working-distribution.json"
    seed = seed or original
    base = read_mass(seed, masks)
    raw = read_mass(original, masks)
    target = recipe["working_objective"]
    moments = np.vstack((np.ones(len(ids)), model.station[ids]))
    density_tests = []
    if optimize_density:
        # Each row is an expectation under a unit-mass distribution. Bounding both
        # signs includes both objective gaps in every minimax step and full replay.
        for objective in (target, full_upper):
            delta = model.edge[ids] - objective
            density_tests.extend((delta, -delta))
        cuts = np.vstack((cuts, density_tests))
        binding["optimize_density"] = True
    else:
        moments = np.vstack((moments, model.edge[ids] - target))
    pool = np.argsort(base)[-128:]
    normalized = moments[:, pool] / np.maximum(abs(moments[:, pool]).max(axis=1)[:, None], 1e-12)
    _, _, pivot = qr(normalized, mode="economic", pivoting=True)
    anchors = pool[pivot[:len(moments)]]
    inverse = np.linalg.inv(moments[:, anchors])
    eliminate = inverse @ moments
    required = np.zeros(len(moments))
    required[0] = 1.
    base[anchors] += inverse @ (required - moments @ base)
    if min(base) < 0:
        raise ValueError("Insufficient anchor mass to satisfy the three moments")
    saved = [read_mass(p, masks) - base for p in history]
    saved.append(raw - base)
    directions = np.column_stack(saved)
    directions = directions[:, abs(directions).max(axis=0) > 1e-13]
    directions *= np.minimum(.7, 8e-4 / np.maximum(1e-10, abs(directions).max(axis=0)))
    directions[anchors] -= inverse @ (moments @ directions)
    widths = .005 * np.sqrt(np.maximum(base, 1e-8))
    active = set(np.r_[np.argsort(base)[-475:], np.argsort(abs(raw - base))[-580:]])
    active.difference_update(anchors)
    recent_steps = []
    if atom_budget is not None:
        free = np.setdiff1d(np.arange(len(ids)), anchors)
        active = set(free[np.argsort(base[free])[-atom_budget:]])
        binding["atom_budget"] = atom_budget
    if collective_pricing:
        if atom_budget is None:
            raise ValueError("Collective pricing requires a bounded set of individual host variables")
        binding["collective_pricing"] = True
    if row_budget is not None:
        if row_budget < 4 or atom_budget is not None or pairing is None:
            raise ValueError("Full-host row pricing needs a certified dual and a row budget of at least four")
        binding["row_budget"] = row_budget
        if line_search:
            binding["line_search"] = True
        if adaptive_radius:
            binding["adaptive_radius"] = True
        if cone_rank:
            binding["full_host_cone_rank"] = cone_rank
        if separate_endpoint:
            binding["endpoint_cone_separation"] = True
        if bundle_rank:
            binding["joint_projection_rank"] = bundle_rank
    if priced_hosts is not None:
        selection = json.loads(priced_hosts.read_bytes())
        new_masks = np.array([h for h,c in selection["added"]],dtype=np.uint64)
        new_costs = -np.array([c for h,c in selection["added"]],dtype=float)
        new_positions = np.searchsorted(masks,new_masks)
        if (selection["state_sha256"] != recipe["state_sha256"] or not np.isfinite(new_costs).all()
                or np.any(new_costs <= 0) or len(new_masks)!=len(np.unique(new_masks))
                or np.any(new_positions >= len(masks)) or not np.array_equal(masks[new_positions],new_masks)):
            raise ValueError("Catalogue pricing and declared hosts do not match")
        binding["catalogue_selection_sha256"] = sha(priced_hosts)
    if degree_face:
        kernel = degree_kernel_rows(model, operators, degree_face != "two-root")
        original = base
        # Choose a seed at the original target density even if later steps
        # are allowed to vary it within their objective-gap residuals.
        initial = np.vstack((moments, model.edge[ids]-target)) if optimize_density else moments
        initial_target = np.r_[required,0.] if optimize_density else required
        base, fixed, fixed_target, rank = project_kernel(base, initial, initial_target, kernel)
        if optimize_density:
            base, fixed, fixed_target, rank = project_kernel(base, moments, required, kernel)
        moments, required = fixed, fixed_target
        binding.update(degree_kernel_blocks=1 if degree_face=="two-root" else 3,
                       degree_kernel_rank=int(rank), projection_mass_change=float(abs(base-original).sum()),
                       initial_degree_kernel_residual=float(abs(kernel @ original).max()))
    out.mkdir(parents=True)
    atomic(out / "inputs.json", dict(state_sha256=recipe["state_sha256"], pricing_sha256=sha(pricing / "recipe.json"),
                                     seed_sha256=sha(seed), history_sha256=[sha(p) for p in history],
                                     anchor_masks=masks[anchors].tolist(), **binding))
    start = monotonic()
    rays = [] if pairing is None else [-slack]
    last_cones = []
    cone_bases, cone_projections = {}, {}
    best = np.inf
    center = base.copy()
    proposal = center
    radius_factor = .015 if adaptive_radius else .2
    for iteration in range(rounds + 1):
        # Measure the entire model at every proposed interpolation point.
        next_best = None
        segment = None
        fractions = (1.,) if iteration == 0 else (1., .85, .60, .35, .15, .05)
        if iteration and line_search:
            from residual_segment import choose_step
            selected, segment = choose_step(
                model, operators, center, proposal, cuts[:working_count], moments,
                required, pairing, slack, kernel if degree_face else None, density_tests,
            )
            fractions = (selected,)
            if selected != 1.:
                endpoint_modes = eigenmodes(model, operators, proposal)
        for fraction in fractions:
            trial = center + fraction * (proposal - center)
            modes = eigenmodes(model, operators, trial)
            if fraction == 1. and row_budget is not None:
                endpoint_modes = modes
            residuals = dict(negative_eigenvalue=max(0., -modes[0][0]),
                             working_cut=max(0., -min(cuts[:working_count] @ trial)),
                             affine=max(abs(moments @ trial - required)), negative_mass=max(0., -min(trial)))
            if pairing is not None:
                residuals.update(average_host_slack=abs(float(slack @ trial)),
                                 sum_absolute_block_pairings=float(abs(pairing @ trial).sum()))
            if degree_face:
                residuals["degree_kernel"] = float(np.max(abs(kernel @ trial)))
            if optimize_density:
                residuals["working_objective_gap"] = abs(density_tests[0] @ trial)
                residuals["full_objective_gap"] = abs(density_tests[2] @ trial)
            error = max(residuals.values())
            if next_best is None or error < next_best[0]:
                next_best = error, trial, modes, residuals
        error, trial, modes, residuals = next_best
        if segment is not None and abs(error - segment["upper"]) > 2e-12:
            raise ArithmeticError("Segment objective differs from independent full-block evaluation")
        improved = error < best
        if improved:
            best, center = error, trial.copy()
            save_distribution(out / "distribution.json", model.hosts, ids, center)
            atomic(out / "best.json", dict(iteration=iteration, maximum=best, residuals=residuals))
        record = dict(iteration=iteration, proposed=error, best=best, atoms=len(ids) if row_budget else len(active),
                      seconds=monotonic()-start)
        if segment is not None:
            record["segment"] = segment
            if adaptive_radius:
                record["proposal_radius_factor"] = radius_factor
        with (out / "iterations.jsonl").open("a") as stream:
            print(json.dumps(record), file=stream)
        print(json.dumps(record), flush=True)
        if best < 9.8e-8 or iteration == rounds:
            break
        if degree_face:
            drift = required - moments @ center
            if np.max(abs(drift)) > 5e-13:
                relative = np.linalg.lstsq(moments*center, drift, rcond=1e-12)[0]
                center += min(1., .5/max(.5, -min(relative))) * center * relative
        else:
            center[anchors] += inverse @ (required - moments @ center)
        if row_budget is not None:
            # Price on the undamped endpoint as well as the accepted center.
            # Distinct low modes in one block supply distinct valid inequalities.
            center_modes = eigenmodes(model, operators, center)
            spectra = (center_modes, endpoint_modes) if improved and iteration else (endpoint_modes,)
            for spectrum in spectra:
                for value, key, vectors in spectrum:
                    if value < -5.5e-8:
                        spec = model.blocks[key]
                        for v in vectors[:, :3].T:
                            rays.append(operators[key] @ (model.compress(spec, np.outer(v, v)) * spec["norm"]))
            def worst(family, point, count):
                values = family @ point
                count = min(count, len(values))
                return np.argpartition(values, count-1)[:count]
            # Rank rows within each family so a large bundle of nearly parallel
            # physical cuts cannot exclude scaled working constraints, or vice versa.
            ray_rows = np.asarray(rays)
            families = (cuts, ray_rows)
            chosen = [np.union1d(np.flatnonzero(family @ center < -.95*best),
                                 np.union1d(worst(family, center, row_budget), worst(family, proposal, row_budget)))
                      for family in families]
            if len(rays) > 6*row_budget:
                keep = np.union1d(chosen[1], np.arange(len(rays)-row_budget, len(rays)))
                rays = [rays[i] for i in keep]
            if adaptive_radius:
                if segment is not None:
                    # If the full physical spectrum accepts only a small part of the
                    # proposal, re-solve in a box near that accepted movement scale.
                    factor = np.clip(2.0 * segment["fraction"], .25, 2.0)
                    radius_factor = float(np.clip(radius_factor * factor, 2e-5, .5))
            else:
                radius_factor = min(.5, 1.15*radius_factor) if improved else max(.01, .5*radius_factor)
            radius = radius_factor * (1e-6 + .025*center)
            if separate_endpoint:
                # A host with zero current mass may enter the face. The added
                # cone cuts test these larger trial steps before interpolation.
                radius += radius_factor * 2e-4
            if degree_face:
                # Restore cuts displaced by the initial affine projection.
                radius += radius_factor * min(1., best/1e-5) * (2e-6 + .02*np.sqrt(center))
            if priced_hosts is not None:
                # Newly admitted hosts can have zero initial mass. Give them
                # room to change the objective by its current residual scale.
                radius[new_positions] = np.maximum(radius[new_positions],
                    radius_factor*np.minimum(.02, 4*best/new_costs))
            cones = []
            if cone_rank:
                center_modes = modes if improved else eigenmodes(model, operators, center)
                threatening = [mode for mode in center_modes[:4] if mode[0] < -5.5e-8]
                if bundle_rank:
                    # Retain at most eight physical blocks from earlier steps, in
                    # the order of the current full-block eigenvalue violations.
                    retained = {key for _, key, _ in center_modes[:8]}
                    cone_bases = {k: v for k, v in cone_bases.items() if k in retained}
                    cone_projections = {k: v for k, v in cone_projections.items() if k in retained}
                    update_cone_bundle(model, operators, center, threatening, cone_rank, bundle_rank,
                                       cone_bases, cone_projections)
                    cones = list(cone_projections.values())
                else:
                    cones = [projected_cone(model, operators, key, vectors[:, :cone_rank], center)
                             for _, key, vectors in threatening]
            for exchange in range(5):
                selected_rows = np.vstack([cuts[chosen[0]], ray_rows[chosen[1]], -slack])
                candidate = all_host_step(center, radius, moments, selected_rows, pairing, max(best, 1e-7), cones,
                                          eliminate_equalities=degree_face)
                predicted = max(-min(selected_rows @ candidate), abs(pairing @ candidate).sum())
                # Reprice all stored rows on the undamped trial. Retain obstructing
                # rows in this solve until its full linear residual is measured.
                added = 0
                for k, family in enumerate(families):
                    values = family @ candidate
                    bad = np.flatnonzero(values < -predicted - .005*best)
                    if len(bad) > row_budget:
                        bad = bad[np.argsort(values[bad])[:row_budget]]
                    new = np.union1d(chosen[k], bad)
                    added += len(new) - len(chosen[k])
                    chosen[k] = new
                if separate_endpoint:
                    # Re-solve at the same center when the linearized trial crosses
                    # a physical block outside the current projected eigenspaces.
                    spectrum = eigenmodes(model, operators, candidate)
                    cutoff = max(predicted, .75*best) + .015*best
                    missed = [item for item in spectrum if item[0] < -cutoff][:3]
                    record = dict(iteration=iteration, exchange=exchange, predicted=float(predicted),
                                  endpoint_spectrum=float(spectrum[0][0]), added_rows=added,
                                  missed_blocks=[list(key) for _, key, _ in missed])
                    if bundle_rank:
                        record["joint_block_ranks"] = [[list(k), basis.shape[1]] for k, basis in cone_bases.items()]
                    with (out / "separation.jsonl").open("a") as stream:
                        print(json.dumps(record), file=stream)
                    if exchange < 4:
                        if bundle_rank:
                            update_cone_bundle(model, operators, candidate, missed, cone_rank, bundle_rank,
                                               cone_bases, cone_projections)
                            cones = list(cone_projections.values())
                        else:
                            for _, key, vectors in missed:
                                cones.append(projected_cone(model, operators, key, vectors[:, :cone_rank], candidate))
                        added += len(missed)
                if added == 0:
                    break
            proposal = np.maximum(candidate, 0.)
            proposal /= proposal.sum()
            continue
        # Cut at the proposal and keep the actual minimizing eigenspaces near the center.
        for value, key, vectors in modes:
            if value < -5.5e-8:
                spec = model.blocks[key]
                v = vectors[:, 0]
                rays.append(operators[key] @ (model.compress(spec, np.outer(v, v)) * spec["norm"]))
        center_modes = eigenmodes(model, operators, center)
        cones = [projected_cone(model, operators, k, vectors, center) for value, k, vectors in center_modes[:7]
                 if value < -5.5e-8]
        indices = np.array(sorted(active))
        atom_width = widths[indices]
        n = len(indices)
        atoms = sparse.coo_matrix((atom_width, (indices, np.arange(n))), shape=(len(ids), n)).tocsr()
        anchor_entries = (-eliminate[:, indices] * atom_width).ravel()
        atoms += sparse.coo_matrix((anchor_entries, (np.repeat(anchors, n), np.tile(np.arange(n), 3))),
                                   shape=atoms.shape).tocsr()
        collective = np.column_stack([directions, *recent_steps]) if recent_steps else directions
        basis = sparse.hstack((sparse.csr_matrix(collective), atoms), format="csr")
        rows = np.vstack([cuts, *rays]) if rays else cuts
        radius = (1e-6 + .025 * center) * (1.6 if iteration % 4 == 3 else 1.)
        scale = max(1e-7, best)
        try:
            candidate, gradient = optimize_step(center, basis, rows, last_cones + cones, radius, scale, pairing)
        except ArithmeticError as error:
            # All diagonal entries of every projected cone are valid Rayleigh cuts.
            # Full block eigenvalues are recomputed even when this LP proposes the step.
            print(f"Retrying with scalar Rayleigh cuts after {error}", flush=True)
            diagonals = [matrix[identity > 0] for matrix, identity in last_cones + cones]
            candidate, gradient = optimize_step(center, basis, np.vstack([rows, *diagonals]), [], radius, scale, pairing)
        last_cones = cones
        proposal = np.maximum(candidate, 0)
        proposal /= proposal.sum()
        gradient -= gradient[anchors] @ eliminate
        price = np.maximum(gradient * widths, -gradient * np.minimum(widths, center))
        if atom_budget is None:
            price[indices] = price[anchors] = 0
            added = np.argsort(price)[-90:]
            active.update(added[price[added] > 1e-8])
        else:
            # Keep substantial changes; price the remaining slots over all declared hosts.
            movement = proposal - center
            movement[anchors] -= inverse @ (moments @ movement)
            if np.max(abs(movement)) > 1e-13:
                recent_steps = (recent_steps + [movement])[-(12 if collective_pricing else 8):]
            if collective_pricing:
                priced = price_host_movement(gradient, center, radius, moments)
                if np.max(abs(priced)) > 1e-13:
                    recent_steps = (recent_steps + [priced])[-12:]
            changed = abs(movement[indices]) / widths[indices]
            carry = indices[np.argsort(changed)[-max(1, atom_budget // 3):]]
            active = set(carry)
            available = np.setdiff1d(free, carry)
            if len(available):
                added = available[np.argsort(price[available])[-(atom_budget - len(carry)):]]
                active.update(added)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "checkpoint", "pricing", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=Path, help="An earlier same-arm distribution. Defaults to the working LP solution.")
    parser.add_argument("--history", type=Path, nargs="*", default=[])
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--certified-dual", type=Path, help="Include host slack and total absolute block complementarity for this verified priced dual.")
    parser.add_argument("--atom-budget", type=int, help="Limit individual free weights per projected solve and retain the last eight collective steps.")
    parser.add_argument("--collective-pricing", action="store_true",
                        help="Also price simultaneous movements on all declared hosts at fixed mass, degree and density.")
    parser.add_argument("--row-budget", type=int, help="Use all declared hosts and price working and Rayleigh inequalities.")
    parser.add_argument("--optimize-density", action="store_true",
                        help="Include both density objective gaps in the full-host minimax residual.")
    parser.add_argument("--cone-rank", type=int, default=0,
                        help="Add projected PSD cones on the four worst blocks to each full-host pricing step.")
    parser.add_argument("--degree-face", nargs="?",choices=("two-root","all"),const="all",
                        help="Project onto the two-root degree null direction, optionally with both three-root lifts.")
    parser.add_argument("--priced-hosts", type=Path,
                        help="Use the reduced costs from this catalogue selection for the new host movement bounds.")
    parser.add_argument("--separate-endpoint", action="store_true",
                        help="Allow new host mass and separate the full endpoint spectrum inside each trust-region solve.")
    parser.add_argument("--bundle-rank", type=int, default=0,
                        help="Merge successive negative eigenspaces of each physical block into a single PSD constraint.")
    parser.add_argument("--line-search", action="store_true",
                        help="Choose the step length by supporting lines of the full measured residual.")
    parser.add_argument("--adaptive-radius", action="store_true",
                        help="Resize the next host movement box using the accepted line-search fraction.")
    args = parser.parse_args()
    if args.rounds < 0 or args.output.exists():
        parser.error("Use a nonnegative round budget and a new output directory")
    refine(args.cache, args.checkpoint, args.pricing, args.output, args.seed, args.history, args.rounds,
           args.certified_dual, args.atom_budget, args.collective_pricing, args.row_budget, args.optimize_density, args.cone_rank, args.degree_face, args.priced_hosts, args.separate_endpoint, args.bundle_rank, args.line_search, args.adaptive_radius)
