"""Compare two certified ordinary searches at equal primary and exchange budgets."""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent)]
from check_block_rescaling import degree_coefficient
from check_pure_exchange import check
from independent_verify import read_distribution


def compare(control, rounds, epochs):
    result = {}
    for stationary in (False, True):
        folder = control / (
            ("stationary-" if stationary else "") + f"exchange-{epochs}"
        )
        verification = control.parent.parent
        run = (
            verification.parent / "experiments/without-root" if stationary else control
        )
        primary = (
            verification / "checkpoints" / str(rounds) / "without-root"
            if stationary
            else None
        )
        proof = check(run, folder, primary)
        if (proof["primary_round"], proof["epochs"]) != (rounds, epochs):
            raise ValueError("Different computational budgets")
        cert = json.loads((folder / "certificate.json").read_bytes())
        multiplier = Fraction(cert["stationarity"], cert["den"])
        if bool(multiplier) != stationary:
            raise ValueError("Incorrect degree multiplier for this comparison")
        rows, weights, _, digest = read_distribution(folder / "distribution.json")
        density = (
            sum(h.bit_count() * w for (h, _), w in zip(rows, weights, strict=True)) / 35
        )
        raw = sum(
            degree_coefficient(h) * w for (h, _), w in zip(rows, weights, strict=True)
        )
        epoch = json.loads((folder / "epoch.json").read_text(), parse_float=Fraction)
        if abs(abs(density - epoch["achieved"]) - epoch["density_gap"]) > Fraction(
            1, 10**12
        ) or abs((raw if stationary else 0) - epoch["stationarity"]) > Fraction(
            1, 10**12
        ):
            raise ArithmeticError(
                "Saved distribution disagrees with the solver journal"
            )
        result["stationary" if stationary else "pure"] = {
            "certificate_sha256": proof["certificate_sha256"],
            "target": proof["exchanged_target"],
            "maximum": proof["exact_host_maximum"],
            "ordinary_squares": proof["ordinary_squares"],
            "degree_multiplier": str(multiplier),
            "distribution_sha256": digest,
            "degree_moment_of_saved_masses": str(raw),
        }
    return {
        "rounds": rounds,
        "epochs": epochs,
        **result,
        "target_difference": str(
            Fraction(result["pure"]["target"])
            - Fraction(result["stationary"]["target"])
        ),
        "exact_maximum_difference": str(
            Fraction(result["pure"]["maximum"])
            - Fraction(result["stationary"]["maximum"])
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    args = parser.parse_args()
    print(
        json.dumps(compare(args.control.resolve(), args.rounds, args.epochs), indent=2)
    )
