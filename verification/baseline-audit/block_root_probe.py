"""Reconstruct a rational block-scale perturbation certificate or verify its lower witness."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import lcm
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_block_rescaling import check as check_scales
from check_rayleigh import check as check_rayleigh


def materialize(source, ray_path, recipe_path, output):
    raw, ray_bytes = source.read_bytes(), ray_path.read_bytes()
    recipe = json.loads(recipe_path.read_bytes())
    if (
        sha256(raw).hexdigest() != recipe["source_sha256"]
        or sha256(ray_bytes).hexdigest() != recipe["ray_sha256"]
    ):
        raise ValueError("Unknown ordinary certificate or auxiliary direction")
    cert, ray = json.loads(raw), json.loads(ray_bytes)
    scales = list(map(F, recipe["ordinary_scales"]))
    weight, degree = F(recipe["root_weight"]), F(recipe["stationarity"])
    if (
        any(s < 0 for s in scales)
        or weight <= 0
        or not ray["second"]
        or ray["aux"] != cert["aux"]
        or any(b["second"] for b in cert["blocks"])
    ):
        raise ValueError("Invalid rescaled certificate")
    old_den = cert["den"]
    den = lcm(
        degree.denominator,
        weight.denominator,
        *(old_den * s.denominator for s in scales),
    )
    nonzero = []
    for s, block in zip(scales, cert["blocks"], strict=True):
        if s:
            factor = (den // (old_den * s.denominator)) * s.numerator
            for term in block["terms"]:
                term[0] *= factor
            nonzero.append(block)
    new = {k: ray[k] for k in ("s", "l", "root", "flags", "second")}
    nonzero.append({**new, "terms": [[int(den * weight), ray["vector"]]]})
    cert.update(blocks=nonzero, den=den, stationarity=int(den * degree))
    proposed = F(recipe["target"])
    cert["target"] = [proposed.numerator, proposed.denominator]
    with output.open("x") as f:
        json.dump(cert, f, separators=(",", ":"))
        f.write("\n")


def lower(source, ray, witness):
    cert = json.loads(source.read_bytes())
    direction = json.loads(ray.read_bytes())
    if any(b["second"] for b in cert["blocks"]) or (
        direction["s"], direction["l"], direction["second"], direction["aux"]
    ) != (4, 5, True, cert["aux"]):
        raise ValueError("Expected an ordinary source and a compatible four-root direction")
    del cert
    ordinary = check_scales(source, witness, free_stationarity=True)
    added = check_rayleigh(witness, ray)
    if (
        ordinary["witness_sha256"] != added["distribution_sha256"]
        or ordinary["restricted_ordinary_lower_bound"] != added["density"]
        or F(added["stationarity"])
        or F(added["rayleigh_quotient"]) < 0
    ):
        raise ValueError("Witness fails the extended dictionary")
    return {
        **ordinary,
        "added_ray_sha256": added["ray_sha256"],
        "added_rayleigh_quotient": added["rayleigh_quotient"],
        "restricted_extended_lower_bound": added["density"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "ray"):
        parser.add_argument(k, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("recipe", type=Path)
    build.add_argument("output", type=Path)
    audit = sub.add_parser("lower")
    audit.add_argument("witness", type=Path)
    a = parser.parse_args()
    if a.command == "build":
        materialize(a.source, a.ray, a.recipe, a.output)
    else:
        print(json.dumps(lower(a.source, a.ray, a.witness), indent=2))
