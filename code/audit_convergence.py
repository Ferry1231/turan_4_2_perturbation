"""Re-evaluate a terminal host distribution and its certificate on the full model."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from search import AUXILIARY, Incumbent, Seven, complementarity_residuals


def audit(cache, run, tolerance, checkpoint=None, ray_file=None, omitted_ray=None):
    if not __debug__:
        raise RuntimeError("The numerical audit requires assertions enabled")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Expected a positive finite audit tolerance")
    candidate = run / "converged.json"
    witness = run / "distribution.json"
    if checkpoint is not None:
        if checkpoint < 1:
            raise ValueError("Expected a positive checkpoint number")
        candidate = run / f"incumbent-{checkpoint}.json"
        witness = run / "witnesses" / f"round-{checkpoint}.json"
    certificate = json.loads(candidate.read_text())
    origin = json.loads((run / "origin.json").read_text())
    assert origin["initial_host_masks"] == [0] and origin["initial_directions"] == 0
    assert tuple(certificate["aux"]) == tuple(origin["aux"]) == AUXILIARY
    assert np.isfinite(float(certificate["stationarity"]))
    assert all(
        np.isfinite(float(w)) and float(w) > 0 for _, _, w in certificate["terms"]
    )
    if (
        omitted_ray is not None
        and ray_file is not None
        and omitted_ray.resolve() == ray_file.resolve()
    ):
        raise ValueError("Use different output files for the two directions")
    if omitted_ray is not None and origin["perturb"]:
        raise ValueError("Only the ordinary search omits the four-root blocks")
    model = Seven(cache, origin["perturb"] or omitted_ray is not None, stationarity=origin.get("stationarity", True))
    if not model.use_stationarity and Fraction(certificate["stationarity"]) != 0:
        raise ValueError("Station-free search produced a nonzero degree multiplier")
    distribution = json.loads(witness.read_text())
    masks = np.array([h for h, w in distribution], dtype=np.uint64)
    mass = np.array([float(Fraction(w)) for h, w in distribution])
    assert len(mass) and np.all(np.isfinite(mass))
    idx = np.searchsorted(model.hosts, masks)
    assert len(np.unique(idx)) == len(idx) and np.array_equal(model.hosts[idx], masks)
    matrices = model.operators(idx)
    block_spectra = []
    eigenpair_errors = []
    rays = {}
    omitted_spectra = []
    for key, spec in model.blocks.items():
        orbit_mass = (matrices[key].T @ mass) * spec["norm"] / spec["sizes"]
        moment = orbit_mass[spec["inv"]]
        values, vectors = eigh(moment, subset_by_index=(0, 0), driver="evr")
        s, size, root, second = key
        omitted = second and not origin["perturb"]
        destination = omitted_ray if omitted else ray_file
        if destination is not None and (
            destination not in rays or values[0] < rays[destination][0]
        ):
            vector = vectors[:, 0]
            integer_ray = {
                "s": s,
                "l": size,
                "root": root,
                "second": second,
                "flags": spec["flags"],
                "aux": list(AUXILIARY),
                "vector": np.rint(vector / max(abs(vector)) * (1 << 24))
                .astype(int)
                .tolist(),
            }
            rays[destination] = (float(values[0]), integer_ray)
        spectra = omitted_spectra if omitted else block_spectra
        spectra.append(
            {
                "root_size": s,
                "flag_size": size,
                "root_mask": root,
                "perturbation": second,
                "minimum_eigenvalue": float(values[0]),
            }
        )
        if not omitted:
            eigenpair_errors.append(
                float(max(abs(moment @ vectors[:, 0] - values[0] * vectors[:, 0])))
            )
    selected = Incumbent(model, candidate)
    maximum = float(max(selected.scores))
    density = float(model.edge[idx] @ mass)
    errors = {
        "probability_sum": abs(float(mass.sum()) - 1),
        "negative_mass": max(0.0, float(-mass.min())),
        "stationarity": abs(float(model.station[idx] @ mass)),
        "negative_eigenvalue": max(
            0.0, -min(b["minimum_eigenvalue"] for b in block_spectra)
        ),
        "eigenpair_error": max(eigenpair_errors),
        "gap": abs(maximum - density),
        "reported_maximum": abs(maximum - float(certificate["upper"])),
    }
    if checkpoint is None:
        errors.update(complementarity_residuals(model, selected, idx, matrices, mass))
    within_tolerance = all(np.isfinite(x) and x < tolerance for x in errors.values())
    for path, (_, ray) in rays.items():
        path.write_text(json.dumps(ray, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            {
                "maximum": maximum,
                "density": density,
                "blocks": len(block_spectra),
                "active_hosts": len(mass),
                "checkpoint": checkpoint,
                "within_tolerance": within_tolerance,
                "residuals": errors,
                "block_spectra": block_spectra,
                **(
                    {"omitted_perturbation_blocks": omitted_spectra}
                    if omitted_spectra
                    else {}
                ),
            },
            indent=2,
        )
    )
    if not within_tolerance:
        if checkpoint is not None:
            print("CHECKPOINT ABOVE TOLERANCE")
            return
        raise ArithmeticError("Terminal witness exceeds numerical tolerance")
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument(
        "--ray",
        type=Path,
        help="Save an integer direction for an exact Rayleigh-quotient check.",
    )
    parser.add_argument(
        "--round",
        type=int,
        dest="checkpoint",
        help="Report residuals of a saved paired incumbent and distribution.",
    )
    parser.add_argument(
        "--omitted-ray",
        type=Path,
        help="Test all four omitted perturbation blocks on the ordinary witness and save the worst direction.",
    )
    args = parser.parse_args()
    audit(
        args.cache,
        args.run,
        args.tolerance,
        args.checkpoint,
        args.ray,
        args.omitted_ray,
    )
