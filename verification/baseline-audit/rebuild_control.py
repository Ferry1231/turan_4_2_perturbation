"""Rebuild the station-free control using only integers and the public scale recipe."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


def rebuild(source, recipe):
    p = json.loads(recipe.read_bytes())
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != p["source_sha256"]:
        raise ValueError("Wrong ordinary certificate")
    c = json.loads(raw)
    scales = p["numerators"]
    grid = p["block_scale_grid"]
    if (
        len(scales) != len(c["blocks"])
        or any(b["second"] for b in c["blocks"])
        or type(grid) is not int
        or grid <= 0
        or any(type(n) is not int or n < 0 for n in scales)
    ):
        raise ValueError("Invalid scales or nonordinary input")
    for b, n in zip(c["blocks"], scales):
        for t in b["terms"]:
            t[0] *= n
    c["blocks"] = [b for b, n in zip(c["blocks"], scales) if n]
    c["den"] *= grid
    c["stationarity"] = 0
    target = Fraction(p["target"])
    c["target"] = [target.numerator, target.denominator]
    raw = json.dumps(c, separators=(",", ":")).encode()
    if sha256(raw).hexdigest() != p["certificate_sha256"]:
        raise ValueError("Control certificate hash mismatch")
    return raw


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("source", "recipe", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with args.output.open("xb") as f:
        f.write(rebuild(args.source, args.recipe))
