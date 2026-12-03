"""Fit nonnegative scales for ordinary blocks with the stationarity multiplier fixed to zero."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from search import Seven, weighted_gram


def fit(model_path, certificate, work, report, basis_output=None):
    model = Seven(model_path, False)
    raw = certificate.read_bytes()
    digest = sha256(raw).hexdigest()
    c = json.loads(raw)
    del raw
    assert all(not b["second"] for b in c["blocks"])
    A = np.empty((len(model.hosts), len(c["blocks"])))
    for i, b in enumerate(c["blocks"]):
        key = (b["s"], b["l"], b["root"], False)
        spec = model.blocks[key]
        assert b["flags"] == spec["flags"]
        gram = weighted_gram([(v, float(Fraction(w, c["den"]))) for w, v in b["terms"]])
        mats = model.zeros()
        model.place(mats, key, model.compress(spec, gram) * spec["norm"])
        A[:, i] = model.scan(mats)
    scale = np.maximum(abs(A).max(axis=0), 1e-16)
    A /= scale
    active = np.unique(np.r_[np.arange(0, len(A), 613), np.argmax(model.edge)])
    m = A.shape[1]
    for step in range(100):
        sol = linprog(
            np.r_[np.zeros(m), 1],
            A_ub=np.column_stack((A[active], -np.ones(len(active)))),
            b_ub=-model.edge[active],
            bounds=[(0, None)] * m + [(0, 1)],
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        scores = model.edge + A @ sol.x[:-1]
        gap = scores.max() - sol.x[-1]
        if gap < 1e-9:
            break
        active = np.union1d(active, np.argpartition(scores, -64)[-64:])
    if basis_output is not None:
        masses = -sol.ineqlin.marginals
        used = sol.x[:-1] > 0
        design = np.column_stack((np.ones(len(active)), A[active][:, used]))
        support = list(np.flatnonzero(masses > 0))
        # A tight row with zero primal mass may still determine a dual scale.
        for i in np.flatnonzero((masses == 0) & (sol.ineqlin.residual <= 1e-10)):
            if len(support) == design.shape[1]:
                break
            if np.linalg.matrix_rank(design[support + [i]]) > len(support):
                support.append(i)
        if len(support) != design.shape[1]:
            raise ArithmeticError("The active indices did not define a square basis")
        basis = dict(source_sha256=digest, include_perturbation=False, free_stationarity=False,
                     hosts=sorted(int(h) for h in model.hosts[active[support]]),
                     zero_scales=np.flatnonzero(sol.x[:-1] == 0).tolist())
        basis_output.write_text(json.dumps(basis, indent=2) + "\n")
    grid = 2**35
    scales = [round(float(x) * grid) for x in sol.x[:-1] / scale]
    assert min(scales) >= 0
    for b, z in zip(c["blocks"], scales):
        for term in b["terms"]:
            term[0] *= z
    c["blocks"] = [b for b, z in zip(c["blocks"], scales) if z]
    c["den"] *= grid
    c["stationarity"] = 0
    upper = float((model.edge + A @ (scale * np.array(scales) / grid)).max())
    target = Fraction(math.ceil(upper * 10**10) + 1, 10**10)
    c["target"] = [target.numerator, target.denominator]
    out = json.dumps(c, separators=(",", ":")).encode()
    (work / "pure-refit.json").write_bytes(out)
    report.write_text(
        json.dumps(
            dict(
                source_sha256=digest,
                certificate_sha256=sha256(out).hexdigest(),
                block_scale_grid=grid,
                numerators=scales,
                positive_blocks=sum(z > 0 for z in scales),
                target=str(target),
                iterations=step + 1,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("model", "certificate", "work", "report"):
        p.add_argument(n, type=Path)
    p.add_argument("--basis-output", type=Path, help="Save the active host and block indices for exact reconstruction.")
    a = p.parse_args()
    fit(a.model, a.certificate, a.work, a.report, a.basis_output)
