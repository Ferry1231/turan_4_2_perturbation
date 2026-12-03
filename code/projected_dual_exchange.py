"""Compare diagonal and unrestricted PSD corrections in identical priced flag subspaces."""

import argparse
import json
from collections import defaultdict
from itertools import chain
from pathlib import Path

import mosek
import numpy as np
from audit_working_master import sha
from compact_gram import best_step, spectral_groups, weight_groups
from refine_priced_witness import (
    append_rows,
    eigenmodes,
    enrich_cone_basis,
    projected_cone,
    read_mass,
)
from search import Directions, Seven, atomic, pack_solution, save_distribution
from spectral_exchange import additional_hosts

UNIT = 1e6


def packed_pairs(rank):
    return [(i, j) for j in range(rank) for i in range(j, rank)]


def solve(columns, layout, slack, groups, stationary, diagonal):
    """Optimize a correction to an incumbent on a common set of host inequalities."""
    count = columns.shape[1]
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 3)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        for parameter in (
            mosek.dparam.intpnt_co_tol_pfeas,
            mosek.dparam.intpnt_co_tol_dfeas,
            mosek.dparam.intpnt_co_tol_rel_gap,
        ):
            task.putdouparam(parameter, 1e-10)
        task.appendvars(count + 1)
        task.putvarboundsliceconst(0, count + 1, mosek.boundkey.fr, 0.0, 0.0)
        task.putvarboundsliceconst(
            0, groups + 1, mosek.boundkey.ra, -0.25 * UNIT, 0.25 * UNIT
        )
        if not stationary:
            task.putvarbound(0, mosek.boundkey.fx, 0.0, 0.0)
        for start, rank in layout:
            pairs = packed_pairs(rank)
            diag = []
            for k, (i, j) in enumerate(pairs, start):
                if i == j:
                    diag.append(k)
                    task.putvarbound(k, mosek.boundkey.lo, 0.0, 0.0)
                elif diagonal:
                    task.putvarbound(k, mosek.boundkey.fx, 0.0, 0.0)
            r = task.getnumcon()
            task.appendcons(1)
            task.putarow(r, diag, [1.0] * rank)
            task.putconbound(r, mosek.boundkey.up, 0.0, 3 * UNIT)
            if not diagonal:
                first = task.getnumafe()
                task.appendafes(len(pairs))
                for k in range(len(pairs)):
                    task.putafefentry(first + k, start + k, 1.0)
                task.appendaccseq(task.appendsvecpsdconedomain(len(pairs)), first, None)
        offset = task.getnumcon()
        append_rows(
            task,
            np.column_stack((columns, -np.ones(len(slack)))),
            UNIT * slack,
            mosek.boundkey.up,
        )
        task.putcj(count, 1.0)
        reason = task.optimize()
        st = mosek.soltype.itr
        if not task.solutiondef(st) or task.getsolsta(st) not in (
            mosek.solsta.optimal,
            mosek.solsta.unknown,
        ):
            raise ArithmeticError(f"No conic correction returned: {reason}")
        solution = np.asarray(task.getxx(st)) / UNIT
        mass = -np.asarray(task.gety(st))[offset:]
    if not np.isfinite(solution).all() or not np.isfinite(mass).all():
        raise ArithmeticError("Nonfinite restricted solution")
    if abs(mass.sum() - 1) > 1e-5 or mass.min() < -1e-6:
        raise ArithmeticError(
            "Host multipliers do not form an approximate probability distribution"
        )
    mass = np.maximum(mass, 0.0)
    return solution[:-1], solution[-1], mass / mass.sum()


def unpack_psd(solution, start, rank):
    matrix = np.zeros((rank, rank))
    for k, (i, j) in enumerate(packed_pairs(rank), start):
        matrix[i, j] = matrix[j, i] = solution[k] / (1 if i == j else np.sqrt(2))
    return matrix


def factors(bases, layout, solution):
    """Convert each small cone matrix to integer flag directions with positive weights."""
    terms = []
    for (key, basis), (start, rank) in zip(bases, layout, strict=True):
        matrix = unpack_psd(solution, start, rank)
        values, vectors = np.linalg.eigh(matrix)
        if values[0] < -2e-7 or np.trace(matrix) > 3 + 2e-6:
            raise ArithmeticError(
                "The returned cone correction violates its PSD or trace constraint"
            )
        for value, v in zip(values, vectors.T, strict=True):
            if value <= 0:
                continue
            direction = basis @ v
            norm = max(abs(direction))
            vector = np.rint(direction / norm * (1 << 38)).astype(np.int64).tolist()
            terms.append((key, vector, float(value * norm**2)))
    return terms


def grow_bases(bases, modes, cap, block_limit):
    """Add independently priced modes while preserving the preceding subspaces."""
    by_key = dict(bases)
    added = 0
    for value, key, vectors in modes:
        if value >= -8e-8:
            break
        if key not in by_key and len(by_key) >= block_limit:
            continue
        old = by_key.get(key, vectors[:, :0])
        if old.shape[1] >= cap:
            continue
        new = vectors[:, : min(2, cap - old.shape[1])]
        remainder = new - old @ (old.T @ new)
        extra, singular, _ = np.linalg.svd(remainder, full_matrices=False)
        extra = extra[:, singular > 1e-5]
        if not extra.shape[1]:
            continue
        extra, _ = np.linalg.qr(extra - old @ (old.T @ extra))
        joined = np.column_stack((old, extra))
        if np.max(abs(joined.T @ joined - np.eye(joined.shape[1]))) > 1e-8:
            raise ArithmeticError("The enriched physical basis is not orthonormal")
        by_key[key] = joined
        added += extra.shape[1]
    return list(by_key.items()), added


def replace_saturated_modes(bases, modes, layout, solution, cap, limit):
    """Price directions outside full subspaces and retain the largest PSD factors."""
    by_key = dict(bases)
    positions = dict(zip(by_key, layout, strict=True))
    replaced = []
    for value, key, vectors in modes:
        if value >= -1e-7 or len(replaced) >= limit:
            break
        if key not in by_key:
            continue
        old = by_key[key]
        start, rank = positions[key]
        if rank != cap or rank == old.shape[0]:
            continue
        incoming = vectors[:, :2]
        remainder = incoming - old @ (old.T @ incoming)
        singular = np.linalg.svd(remainder, compute_uv=False)
        if not np.any(singular > 0.05):
            continue
        # Keep both priced eigenvectors exactly. In their orthogonal complement
        # maximize the trace retained from the positive part of the old correction.
        matrix = unpack_psd(solution, start, rank)
        values, eigenspace = np.linalg.eigh(matrix)
        values = np.maximum(values, 0)
        factors = (old @ eigenspace) * np.sqrt(values)
        basis = enrich_cone_basis(old, incoming, rank, -(factors @ factors.T))
        if (
            basis.shape[1] != rank
            or np.linalg.norm(incoming - basis @ (basis.T @ incoming)) > 1e-8
        ):
            raise ArithmeticError(
                "The replaced subspace lost an incoming physical direction"
            )
        removed = max(0.0, float(values.sum() - np.linalg.norm(basis.T @ factors) ** 2))
        by_key[key] = basis
        leading = incoming[:, 0]
        replaced.append(
            {
                "block": list(key),
                "negative_eigenvalue": value,
                "new_modes": int(np.sum(singular > 0.05)),
                "leading_outside_before": float(np.linalg.norm(remainder[:, 0])),
                "leading_outside_after": float(
                    np.linalg.norm(leading - basis @ (basis.T @ leading))
                ),
                "removed_trace": removed,
            }
        )
    return list(by_key.items()), replaced


def run(
    cache,
    primary,
    proof,
    round_number,
    output,
    rank,
    block_limit,
    steps,
    rotate,
    grow_rank,
    replace_blocks=0,
):
    origin = json.loads((primary / "origin.json").read_bytes())
    source = primary / f"incumbent-{round_number}.json"
    witness = primary / "witnesses" / f"round-{round_number}.json"
    provenance = json.loads((proof / "provenance.json").read_bytes())
    lineage = None
    if (proof / "lineage.json").is_file():
        lineage = json.loads((proof / "lineage.json").read_bytes())
        if (
            lineage["primary_round"] != round_number
            or lineage["origin_sha256"] != sha(primary / "origin.json")
            or lineage["incumbent_sha256"] != sha(source)
            or lineage["witness_sha256"] != sha(witness)
            or lineage["candidate_sha256"] != provenance["source_sha256"]
        ):
            raise ValueError("Exchange lineage does not match the primary cold run")
        source = proof / "candidate.json"
        witness = proof / "witness/distribution.json"
        ray = json.loads((proof / "witness/rayleigh.json").read_bytes())
        if sha(witness) != ray["distribution_sha256"]:
            raise ValueError(
                "The exchanged distribution does not match its audited Rayleigh quotient"
            )
    source_hash = sha(source)
    log = (proof / "verification.log").read_text().splitlines()
    if (
        origin["initial_host_masks"] != [0]
        or origin["initial_directions"] != 0
        or provenance["source_sha256"] != source_hash
        or provenance["solution_iteration"] != round_number
        or log[-1] != "PASS"
        or f"Certificate SHA-256 {provenance['certificate_sha256']}" not in log
        or sha(proof / "certificate.json") != provenance["certificate_sha256"]
    ):
        raise ValueError("Expected a checked primary incumbent from this cold run")
    seed = json.loads(source.read_bytes())
    stationary = origin.get("stationarity", True)
    station = float(seed["stationarity"])
    if (
        seed["aux"] != [9, 16]
        or (not stationary and station)
        or any(
            float(w) <= 0 or (key[3] and not origin["perturb"])
            for key, _, w in seed["terms"]
        )
    ):
        raise ValueError("The source factors do not match the requested arm")
    model = Seven(cache, origin["perturb"], stationarity=stationary)
    anchors = {}
    if rotate:
        items = spectral_groups(seed)
        for key, group in items:
            if key not in anchors:
                v = np.asarray(group["terms"][0][0], dtype=float)
                anchors[key] = v / np.linalg.norm(v)
        dirs = Directions(model, items)
    else:
        grouped = defaultdict(list)
        for key, v, w in seed["terms"]:
            grouped[tuple(key)].append((v, float(w)))
        dirs = Directions(
            model,
            chain.from_iterable(
                weight_groups(key, block) for key, block in grouped.items()
            ),
        )
    groups = len(dirs.dirs)
    ones = np.ones(groups)
    original_tables = dirs.weighted(ones)
    scores = model.edge + station * model.station + model.scan(original_tables)
    reference = scores.max()
    if abs(reference - float(seed["upper"])) > 1e-9:
        raise ArithmeticError(
            "The reconstructed incumbent differs from the primary scores"
        )
    raw = json.loads(witness.read_bytes())
    masks = np.array(sorted(h for h, _ in raw), dtype=np.uint64)
    support = np.searchsorted(model.hosts, masks)
    if np.any(support >= len(model.hosts)) or not np.array_equal(
        model.hosts[support], masks
    ):
        raise ValueError("Unknown host in the cold-run witness")
    mass = read_mass(witness, masks)
    ops = model.operators(support)
    modes = eigenmodes(model, ops, mass)
    cutoff = 2e-9 if rotate else 8e-8
    bases = []
    for value, key, vectors in modes:
        if value >= -cutoff or len(bases) == block_limit:
            break
        basis = vectors[:, :rank]
        if key in anchors:
            # Extend the priced eigenspace by the leading incumbent factor.
            # Its separate positive multiplier can decrease as the cone rotates.
            v = anchors[key] - basis @ (basis.T @ anchors[key])
            v -= basis @ (basis.T @ v)
            length = np.linalg.norm(v)
            if length > 1e-6:
                basis = np.column_stack((basis, v / length))
        bases.append((key, basis))
    if not bases:
        raise ValueError("No violating physical subspace found")
    ids = np.union1d(support, np.argpartition(scores, -512)[-512:])
    output.mkdir(parents=True)
    atomic(
        output / "inputs.json",
        {
            "primary_round": round_number,
            "source_sha256": source_hash,
            "exchange_epochs": lineage["epochs"] if lineage else 0,
            "origin_sha256": sha(primary / "origin.json"),
            "distribution_sha256": sha(witness),
            "certificate_sha256": provenance["certificate_sha256"],
            "stationarity": stationary,
            "perturbation": origin["perturb"],
            "reference": reference,
            "rank": rank,
            "block_limit": block_limit,
            "rotate_incumbent": rotate,
            "grow_rank": grow_rank,
            "blocks": [list(key) for key, _ in bases],
            "steps": steps,
            **({"replace_saturated_blocks": replace_blocks} if replace_blocks else {}),
        },
    )
    best = {mode: reference for mode in ("diagonal", "psd")}
    for step in range(steps):
        layout = []
        start = 1 + groups
        for _, basis in bases:
            r = basis.shape[1]
            layout.append((start, r))
            start += len(packed_pairs(r))
        ops = model.operators(ids)
        center = np.zeros(len(ids))
        center[np.searchsorted(ids, support)] = mass
        cols = np.column_stack(
            [model.station[ids], dirs.columns(ops)]
            + [
                projected_cone(model, ops, key, basis, center)[0].T
                for key, basis in bases
            ]
        )
        extra = ids
        record = {}
        for mode in ("diagonal", "psd"):
            change, prediction, returned = solve(
                cols,
                layout,
                reference - scores[ids],
                groups,
                stationary,
                mode == "diagonal",
            )
            terms = factors(bases, layout, change)
            coeff = change[1 : 1 + groups]
            if max(abs(change[: 1 + groups])) > 0.25 + 1e-6 or (
                not stationary and abs(change[0]) > 1e-9
            ):
                raise ArithmeticError(
                    "The proposed coefficient changes exceed their bounds"
                )
            if not stationary:
                change[0] = 0.0
            added = Directions(model, [(k, v) for k, v, _ in terms])
            tables = dirs.weighted(coeff)
            for table, update in zip(
                tables, added.weighted(np.array([w for _, _, w in terms])), strict=True
            ):
                table += update
            delta = model.scan(tables) + change[0] * model.station
            discrepancy = np.max(abs(delta[ids] - cols @ change))
            if discrepancy > 1e-8:
                raise ArithmeticError(
                    f"Expanded factors disagree with restricted host coefficients: {discrepancy}"
                )
            # Raising the free epigraph variable to the attained host maximum
            # repairs a numerically optimistic solve without changing any Gram.
            restricted = max(scores[ids] + delta[ids])
            trial = scores + delta
            alpha = best_step(scores, delta, 40)
            achieved = (scores + alpha * delta).max()
            extra = np.union1d(extra, additional_hosts(trial, scores, delta))
            improved = achieved < best[mode]
            if improved:
                best[mode] = achieved
                weighted = chain(
                    dirs.expanded(1 + alpha * coeff),
                    ((k, v, alpha * w) for k, v, w in terms),
                )
                atomic(
                    output / f"{mode}.json",
                    pack_solution(
                        round_number, achieved, station + alpha * change[0], weighted
                    ),
                )
            record[mode] = {
                "restricted": restricted,
                "solver_epigraph": reference + prediction,
                "epigraph_violation": max(0.0, restricted - reference - prediction),
                "full_endpoint": trial.max(),
                "fraction": alpha,
                "maximum": achieved,
                "best": best[mode],
                "factor_error": discrepancy,
            }
            if mode == "psd":
                priced = eigenmodes(model, ops, returned)
                degree = model.station[ids] @ returned
                density = model.edge[ids] @ returned
                means = []
                for key, spec in model.blocks.items():
                    sl = slice(spec["start"], spec["start"] + spec["count"])
                    group = spec["group"]
                    block = original_tables[group][sl] + alpha * tables[group][sl]
                    means.append((ops[key].T @ returned) @ block)
                mean_score = (scores[ids] + alpha * delta[ids]) @ returned
                if (
                    abs(
                        mean_score
                        - density
                        - (station + alpha * change[0]) * degree
                        - sum(means)
                    )
                    > 2e-10
                ):
                    raise ArithmeticError(
                        "The signed block pairings disagree with the full-catalogue score"
                    )
                record[mode]["physical"] = {
                    "minimum_eigenvalue": priced[0][0],
                    "degree_equality_residual": abs(degree) if stationary else None,
                    "density_gap": abs(achieved - density),
                    "mean_host_slack": achieved - mean_score,
                    "absolute_block_pairings": sum(abs(v) for v in means),
                }
                if improved:
                    save_distribution(
                        output / "psd-distribution.json", model.hosts, ids, returned
                    )
                    atomic(
                        output / "psd-residuals.json",
                        dict(
                            step=step,
                            candidate_sha256=sha(output / "psd.json"),
                            distribution_sha256=sha(output / "psd-distribution.json"),
                            **record[mode]["physical"],
                        ),
                    )
        # The diagonal endpoint itself is always an attainable point of the
        # larger cone. Record the raw conic trial separately for comparison.
        record["nested_restricted_upper"] = min(
            record["psd"]["restricted"], record["diagonal"]["restricted"]
        )
        record["nested_catalogue_upper"] = min(best.values())
        added = 0
        if grow_rank and step + 1 < steps:
            if replace_blocks:
                bases, replaced = replace_saturated_modes(
                    bases, priced, layout, change, grow_rank, replace_blocks
                )
                record["replacements"] = replaced
            bases, added = grow_bases(bases, priced, grow_rank, block_limit)
        print(
            json.dumps(dict(step=step, hosts=len(ids), added_modes=added, **record)),
            flush=True,
        )
        if len(extra) == len(ids) and not added and not record.get("replacements"):
            break
        ids = extra


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "primary", "proof", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--replace-blocks", type=int, default=0,
                   help="Replace weakly weighted axes in this many saturated cones using new negative modes.")
    p.add_argument(
        "--grow-rank",
        type=int,
        default=0,
        help="Enrich each cone from the returned distribution up to this dimension.",
    )
    p.add_argument(
        "--rotate-incumbent",
        action="store_true",
        help="Group the incumbent spectrally and allow each new cone to mix with its leading retained factor.",
    )
    a = p.parse_args()
    if (
        a.output.exists()
        or not 2 <= a.rank <= 10
        or min(a.blocks, a.steps) < 1
        or not 0 <= a.replace_blocks <= a.blocks
        or (a.replace_blocks and not a.grow_rank)
        or (a.grow_rank and not a.rank + int(a.rotate_incumbent) <= a.grow_rank <= 24)
    ):
        p.error("Use a fresh directory, rank from two through ten and positive budgets")
    run(
        a.cache,
        a.primary,
        a.proof,
        a.round,
        a.output,
        a.rank,
        a.blocks,
        a.steps,
        a.rotate_incumbent,
        a.grow_rank,
        a.replace_blocks,
    )
