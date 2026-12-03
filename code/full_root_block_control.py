"""Price all four native root PSD blocks while preserving the ordinary Gram shapes."""

import argparse
import json
import sys
from fractions import Fraction as F
from pathlib import Path

import mosek
import numpy as np
from scipy import sparse

from ablate_block_root import block_columns
from audit_working_master import sha
from compact_gram import best_step
from refine_priced_witness import append_rows
from search import Seven, atomic
from spectral_exchange import additional_hosts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from check_root_jensen_budget import five_orbits


def layout(model, offset):
    classes, sizes = five_orbits()
    types = sorted(sizes)
    blocks = []
    for key, b in model.blocks.items():
        if not key[-1]:
            continue
        d = len(b["flags"])
        i, j = np.triu_indices(d)
        # Upper triangle in row order equals the svec lower triangle in column order.
        indices = offset + b["inv"][i, j]
        coefficients = np.where(i == j, 1.0, np.sqrt(2.0))
        loads = np.zeros((len(types), b["count"]))
        for k, h in enumerate(b["flags"]):
            t = classes[h]
            loads[types.index(t), b["inv"][k, k]] += 1 / sizes[t]
        blocks.append((key, offset, indices, coefficients, loads))
        offset += b["count"]
    return blocks, offset


def fit(model, design, scale, coeff, scores, active, blocks, end, unit):
    n = len(coeff)
    operators = model.operators(active)
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, 4)
        task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        for tol in (
            mosek.dparam.intpnt_co_tol_pfeas,
            mosek.dparam.intpnt_co_tol_dfeas,
            mosek.dparam.intpnt_co_tol_rel_gap,
        ):
            task.putdouparam(tol, 1e-10)
        task.appendvars(end + 1)
        task.putvarboundsliceconst(0, end + 1, mosek.boundkey.fr, 0.0, 0.0)
        task.putvarboundslice(
            0,
            n - 1,
            [mosek.boundkey.lo] * (n - 1),
            -coeff[:-1] * scale[:-1] / unit,
            np.zeros(n - 1),
        )
        task.putcj(end, 1.0)
        hs = [design[active] / scale]
        for key, offset, indices, weights, loads in blocks:
            b = model.blocks[key]
            hs.append(operators[key] * b["norm"])
            first = task.getnumafe()
            task.appendafes(len(indices))
            task.putafefentrylist(
                np.arange(first, first + len(indices), dtype=np.int64),
                indices.astype(np.int32),
                weights,
            )
            task.appendaccseq(task.appendsvecpsdconedomain(len(indices)), first, None)
        hs.append(-np.ones((len(active), 1)))
        bound = scores.max()
        append_rows(
            task,
            sparse.hstack(hs, format="csr"),
            (bound - scores[active]) / unit,
            mosek.boundkey.up,
        )
        # The Gram entries in the optimizer are in units of 'unit'.
        jensen = np.hstack(
            [
                np.zeros((len(blocks[0][-1]), n)),
                *[b[-1] for b in blocks],
                np.zeros((len(blocks[0][-1]), 1)),
            ]
        )
        append_rows(task, jensen, np.full(len(jensen), 1 / unit), mosek.boundkey.up)
        reason = task.optimize()
        st = mosek.soltype.itr
        if not task.solutiondef(st):
            raise ArithmeticError(f"No native PSD solution: {reason}")
        x = np.asarray(task.getxx(st))
        mass = -np.asarray(task.gety(st))[: len(active)]
        status = str(task.getsolsta(st))
    if not np.isfinite(x).all() or not np.isfinite(mass).all():
        raise ArithmeticError("Nonfinite native master variables")
    updated = coeff + x[:n] * unit / scale
    updated[:-1] = np.maximum(0.0, updated[:-1])
    mats = model.zeros()
    terms = []
    peaks = np.zeros(len(jensen))
    for key, offset, _, _, loads in blocks:
        b = model.blocks[key]
        physical = (unit * x[offset : offset + b["count"]])[b["inv"]]
        eigen, vectors = np.linalg.eigh(physical)
        positive = eigen > 0
        values = eigen[positive]
        vectors = vectors[:, positive]
        quant = (
            np.rint(
                vectors.T / np.max(abs(vectors), axis=0)[:, None] * (1 << 36)
            ).astype(np.int64)
            if len(values)
            else np.empty((0, len(physical)), dtype=np.int64)
        )
        factors = (
            values * np.max(abs(vectors), axis=0) ** 2 if len(values) else np.zeros(0)
        )
        normalized = quant / (1 << 36)
        gram = normalized.T @ (factors[:, None] * normalized)
        orbit = model.compress(b, gram)
        # Projection may lose invariance under root automorphisms; the orbit
        # average occurs in the actual host scorer and preserves PSD.
        peaks += loads @ orbit
        model.place(mats, key, orbit * b["norm"])
        terms.extend(
            (key, v.tolist(), float(w))
            for v, w in zip(quant, factors, strict=True)
            if w > 0
        )
    shrink = min(1.0, (1 - 1e-9) / max(peaks.max(), 1e-30))
    return (
        updated,
        terms,
        shrink,
        model.scan(mats) * shrink,
        bound + unit * x[-1],
        mass,
        status,
    )


def run(cache, certificate, host_file, out, steps):
    cert = json.loads(certificate.read_bytes())
    if any(b["second"] for b in cert["blocks"]) or cert["aux"] != [9, 16]:
        raise ValueError("Expected the independently trained ordinary reference")
    model = Seven(cache, True)
    design = block_columns(model, cert["blocks"], cert["den"])
    coeff = np.r_[np.ones(len(cert["blocks"])), cert["stationarity"] / cert["den"]]
    scale = np.maximum(abs(design).max(axis=0), 1e-15)
    base = model.edge + design @ coeff
    if not 0 <= float(F(*cert["target"])) - base.max() < 3e-10:
        raise ArithmeticError(
            "Original catalogue maximum does not agree with the signed block design"
        )
    masks = np.asarray(json.loads(host_file.read_bytes()), dtype=np.uint64)
    ids = np.searchsorted(model.hosts, masks)
    if not np.array_equal(model.hosts[ids], masks):
        raise ValueError("Invalid initial host pool")
    active = np.unique(
        np.r_[ids, np.argpartition(base, -220)[-220:], np.arange(0, len(base), 5099)]
    )
    blocks, end = layout(model, len(coeff))
    best = base.max()
    unit = 1e-5
    out.mkdir()
    atomic(
        out / "inputs.json",
        dict(
            source_sha256=sha(certificate),
            initial_host_file_sha256=sha(host_file),
            ordinary_blocks=len(coeff) - 1,
            root_dimensions=[len(model.blocks[b[0]]["flags"]) for b in blocks],
        ),
    )
    for epoch in range(steps):
        w, terms, shrink, root, restricted, mass, status = fit(
            model, design, scale, coeff, base, active, blocks, end, unit
        )
        delta = design @ (w - coeff) + root
        endpoint = base + delta
        t = best_step(base, delta, 48)
        upper = float((base + t * delta).max())
        if upper < best and t:
            best = upper
            weights = coeff + t * (w - coeff)
            atomic(
                out / "recipe.json",
                dict(
                    source_sha256=sha(certificate),
                    catalogue_upper=best,
                    ordinary_scales=[str(x) for x in weights[:-1]],
                    stationarity=str(weights[-1]),
                    root_terms=[
                        [list(key), v, str(x * shrink * t)]
                        for key, v, x in terms
                        if x * shrink * t > 0
                    ],
                ),
            )
        used = mass > 1e-13
        atomic(
            out / "active-law.json",
            [
                [int(h), str(x)]
                for h, x in zip(model.hosts[active][used], mass[used], strict=True)
            ],
        )
        print(
            json.dumps(
                dict(
                    epoch=epoch,
                    hosts=len(active),
                    restricted=restricted,
                    endpoint=float(endpoint.max()),
                    fraction=t,
                    best=best,
                    status=status,
                    support=int(sum(used)),
                )
            ),
            flush=True,
        )
        if endpoint.max() - restricted < 7e-12:
            break
        new = np.union1d(active, additional_hosts(endpoint, base, delta))
        if len(new) == len(active):
            break
        active = new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "certificate", "hosts", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--steps", type=int, default=12)
    a = parser.parse_args()
    run(a.cache, a.certificate, a.hosts, a.output, a.steps)
