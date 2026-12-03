"""Combine a directional lower witness, full-spectrum shift and exact working residuals."""

import argparse
import json
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path


def check(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    physical = read("residuals.json")
    working = read("working-residuals.json")
    ray = read("exact-rayleigh.json")
    tight = read("tight-spectrum.json")
    columns = working["working_columns"]
    digest = sha256((folder / "distribution.json").read_bytes()).hexdigest()
    old = physical["spectrum"]
    identity = ("root_size", "flag_size", "root_mask", "perturbation", "dimension")

    def blocks(report):
        return sorted(tuple(b[k] for k in identity) for b in report["blocks"])

    if not (
        all(
            r["distribution_sha256"] == digest
            for r in (physical, columns, old, ray, tight)
        )
        and working["physical_report_sha256"]
        == sha256((folder / "residuals.json").read_bytes()).hexdigest()
        and physical["certificate_sha256"] == working["certificate_sha256"]
        and tight["all_above_bound"]
        and old["all_above_bound"]
        and blocks(tight) == blocks(old)
        and all(F(b["positive_residual_margin"]) > 0 for b in tight["blocks"])
        and ray["ray_sha256"] == sha256((folder / "ray.json").read_bytes()).hexdigest()
    ):
        raise ValueError(
            "Residual inputs must refer to the same audited law and all its physical blocks"
        )
    spectral_upper = -F(tight["strict_lower_bound"])
    spectral_lower = max(F(0), -F(ray["rayleigh_quotient"]))
    scalar = max(map(F, physical["scalar_residuals"].values()))
    lower = max(scalar, spectral_lower)
    upper = max(
        spectral_upper,
        scalar,
        F(columns["scaled_violation_upper_bound"]),
        F(columns["dual_trace_violation"]),
        F(working["working_optimum_distance_upper"]),
    )
    if not 0 <= spectral_lower <= spectral_upper or not lower <= upper <= F(
        working["joint_residual_upper"]
    ):
        raise ArithmeticError("Inconsistent bounds on the full joint residual")
    return {
        "certificate_sha256": physical["certificate_sha256"],
        "distribution_sha256": digest,
        "spectral_violation_lower": str(spectral_lower),
        "spectral_violation_upper": str(spectral_upper),
        "joint_residual_lower": str(lower),
        "joint_residual_upper": str(upper),
        "width": str(upper - lower),
        "exceeds_one_in_ten_million": lower > F(1, 10**7),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    print(json.dumps(check(parser.parse_args().audit), indent=2))
