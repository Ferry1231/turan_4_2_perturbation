"""Enclose the gain from degree stationarity with the very same 33 ordinary Gram shapes."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
sys.path.insert(0, str(here.parents[1] / "code"))
from check_block_rescaling import check
from compare import read_proof


def compare(source, files):
    primary = read_proof(source.parent)
    pure = json.loads((files / "optimum.json").read_bytes())
    optimum = Fraction(pure["target"])
    if (pure["source_sha256"] != primary["sha256"] or pure["free_stationarity"] is not False
            or pure["include_perturbation"] is not False or Fraction(pure["stationarity"]) != 0):
        raise ValueError("The two models must use the same ordinary Gram shapes")
    pure_log = (files / "optimum.log").read_text().splitlines()
    if (pure_log[-1] != "PASS" or f"Certificate SHA-256 {pure['expanded_certificate_sha256']}" not in pure_log
            or f"exact maximum {optimum} verified upper bound {optimum}" not in pure_log):
        raise ValueError("Missing exact optimum proof for the station-free model")
    result = check(source, files / "stationary-witness.json")
    if result["certificate_sha256"] != primary["sha256"] or primary["perturbation_squares"]:
        raise ValueError("Stationary bound and lower witness refer to different ordinary blocks")
    lower = Fraction(result["restricted_ordinary_lower_bound"])
    upper = Fraction(primary["maximum"])
    if not lower <= upper < optimum:
        raise ArithmeticError("Inconsistent stationary lower and upper objectives")
    return dict(source_sha256=primary["sha256"], ordinary_blocks=len(result["ordinary_block_moments"]),
                station_free_optimum=str(optimum), stationary_witness_sha256=result["witness_sha256"],
                stationary_support=result["support"], stationary_lower=str(lower), stationary_upper=str(upper),
                gain_lower=str(optimum-upper), gain_upper=str(optimum-lower), enclosure_width=str(upper-lower))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("proof_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.source, args.proof_directory), indent=2))
