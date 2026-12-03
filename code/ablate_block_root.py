"""Price one independently separated root square alongside fixed ordinary Gram shapes."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from search import Seven, atomic, weighted_gram


def block_columns(model, blocks, denominator):
    design = np.empty((len(model.hosts), len(blocks) + 1), order="F")
    for i, b in enumerate(blocks):
        key = tuple(b[k] for k in ("s", "l", "root", "second"))
        spec = model.blocks[key]
        if b["flags"] != spec["flags"]:
            raise ValueError("Flag ordering mismatch")
        terms = (
            [(b["vector"], 1.0)]
            if b["second"]
            else [(v, w / denominator) for w, v in b["terms"]]
        )
        gram = weighted_gram(terms)
        mats = model.zeros()
        model.place(mats, key, model.compress(spec, gram) * spec["norm"])
        design[:, i] = model.scan(mats)
    design[:, -1] = model.station
    return design


def study(cache, certificate, witness, ray_file, directory):
    model = Seven(cache, True)
    source = certificate.read_bytes()
    cert = json.loads(source)
    ray = json.loads(ray_file.read_bytes())
    if (
        any(b["second"] for b in cert["blocks"])
        or not ray["second"]
        or ray["aux"] != cert["aux"]
    ):
        raise ValueError(
            "Expected an ordinary certificate and an auxiliary-matched root direction"
        )
    blocks = cert["blocks"]
    design = block_columns(model, [*blocks, ray], cert["den"])
    coeff = np.r_[np.ones(len(blocks)), 0.0, cert["stationarity"] / cert["den"]]
    initial = model.edge + design @ coeff
    target = float(F(*cert["target"]))
    if not 0 <= target - initial.max() < 3e-10:
        raise ValueError("The original maximum does not reconstruct")
    from sys import path

    path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
    from check_root_jensen_budget import five_orbits

    classes, sizes = five_orbits()
    totals = dict.fromkeys(sizes, 0)
    for h, x in zip(ray["flags"], ray["vector"], strict=True):
        totals[classes[h]] += x * x
    peak = max(
        F(v, sizes[h] * max(map(abs, ray["vector"])) ** 2) for h, v in totals.items()
    )
    if not peak > 0:
        raise ValueError("Empty added direction")
    scale = np.maximum(abs(design).max(axis=0), 1e-15)
    units = 1e-7 / scale
    base = initial.max()
    bounds = [(-1 / u, None) for u in units[:-2]] + [
        (0, float(1 / peak) / units[-2]),
        (None, None),
        (None, None),
    ]
    rows = json.loads(witness.read_bytes())
    hosts = np.array([h for h, _ in rows], dtype=np.uint64)
    ids = np.searchsorted(model.hosts, hosts)
    if not np.array_equal(model.hosts[ids], hosts):
        raise ValueError("Illegal input witness host")
    active = np.unique(
        np.r_[
            ids, np.argpartition(initial, -700)[-700:], np.arange(0, len(initial), 2491)
        ]
    )
    best, solution = base, coeff
    costs = np.r_[np.zeros(len(coeff)), 1.0]
    record = dict(
        source_sha256=sha256(source).hexdigest(),
        witness_sha256=sha256(witness.read_bytes()).hexdigest(),
        ray_sha256=sha256(ray_file.read_bytes()).hexdigest(),
        unit_jensen_peak=str(peak),
    )
    directory.mkdir()
    for epoch in range(100):
        scaled = design[active] / scale
        res = linprog(
            costs,
            A_ub=np.c_[scaled, -np.ones(len(active))],
            b_ub=(base - initial[active]) / 1e-7,
            bounds=bounds,
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-8,
                "dual_feasibility_tolerance": 1e-8,
            },
        )
        if not res.success:
            raise ArithmeticError(res.message)
        step = res.x[:-1] * units
        trial = coeff + step
        trial[:-1] = np.maximum(0.0, trial[:-1])
        score = initial + design @ (trial - coeff)
        if (
            abs(float(np.max(score)) - float(np.max(model.edge + design @ trial)))
            > 1e-11
        ):
            raise ArithmeticError(
                "Centered catalogue scan disagrees with the absolute scores"
            )
        upper = float(score.max())
        if upper < best and F(str(trial[-2])) * peak < 1:
            best, solution = upper, trial
        mass = -res.ineqlin.marginals
        positive = mass > 1e-13
        atomic(
            directory / "active-law.json",
            [
                [int(model.hosts[j]), str(float(w))]
                for j, w in zip(active[positive], mass[positive], strict=True)
            ],
        )
        atomic(
            directory / "recipe.json",
            {
                **record,
                "ordinary_scales": [str(x) for x in solution[:-2]],
                "root_weight": str(solution[-2]),
                "stationarity": str(solution[-1]),
                "catalogue_upper": best,
            },
        )
        print(
            json.dumps(
                dict(
                    epoch=epoch,
                    active=len(active),
                    support=int(sum(positive)),
                    restricted=base + res.fun * 1e-7,
                    upper=upper,
                    best=best,
                    root_weight=float(trial[-2]),
                )
            ),
            flush=True,
        )
        if upper - (base + res.fun * 1e-7) < 7e-13:
            break
        indices = np.argpartition(score, -96)[-96:]
        new = np.union1d(active, indices)
        if len(new) == len(active):
            raise ArithmeticError("The pricing residual is positive with no new host")
        active = new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "certificate", "witness", "ray", "output"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    study(a.cache, a.certificate, a.witness, a.ray, a.output)
