"""Verify a matched lower and upper certificate for a fixed family of Gram matrices."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

from check_block_rescaling import check


def expand(source, record):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["source_sha256"]:
        raise ValueError("The source certificate does not match the frozen matrices")
    cert = json.loads(raw)
    gamma = Fraction(record["stationarity"])
    free_stationarity = record.get("free_stationarity", True)
    if type(free_stationarity) is not bool or (not free_stationarity and gamma):
        raise ValueError("Invalid degree multiplier for the declared rescaling model")
    target = Fraction(record["target"])
    scales = [Fraction(s) for s in record["block_scales"]]
    if len(scales) != len(cert["blocks"]) or min(scales) < 0:
        raise ValueError("Expected one nonnegative scale per source block")
    if type(record["include_perturbation"]) is not bool:
        raise ValueError("Expected a Boolean choice of model")
    multiple = math.lcm(gamma.denominator, *(s.denominator for s in scales))
    blocks = []
    for block, scale in zip(cert["blocks"], scales):
        if not scale:
            continue
        if block["second"] and not record["include_perturbation"]:
            raise ValueError("Positive perturbation scale in the ordinary model")
        factor = scale.numerator * (multiple // scale.denominator)
        terms = [[factor * weight, vector] for weight, vector in block["terms"]]
        blocks.append({**block, "terms": terms})
    cert["den"] *= multiple
    cert["blocks"] = blocks
    cert["stationarity"] = gamma.numerator * (cert["den"] // gamma.denominator)
    cert["target"] = [target.numerator, target.denominator]
    return json.dumps(cert, separators=(",", ":")).encode()


def verify(source, directory, workers):
    record = json.loads((directory / "optimum.json").read_bytes())
    augmented = record["include_perturbation"]
    target = Fraction(record["target"])
    data = expand(source, record)
    digest = hashlib.sha256(data).hexdigest()
    if digest != record["expanded_certificate_sha256"]:
        raise ValueError("Expanded certificate digest mismatch")
    proof = check(source, directory / "witness.json", augmented,
                  free_stationarity=record.get("free_stationarity", True))
    field = (
        "restricted_augmented_lower_bound"
        if augmented
        else "restricted_ordinary_lower_bound"
    )
    if Fraction(proof[field]) != target:
        raise ArithmeticError("Lower and upper objectives differ")
    if proof["witness_sha256"] != record["witness_sha256"]:
        raise ValueError("Host distribution digest mismatch")
    print(
        f"Verified exact lower objective on {proof['support']} legal hosts.", flush=True
    )
    with tempfile.TemporaryDirectory() as temp:
        cert = Path(temp) / "certificate.json"
        cert.write_bytes(data)
        checker = Path(__file__).with_name("independent_verify.py")
        command = [sys.executable, "-I", str(checker), str(cert)]
        if workers is not None:
            command.extend(["--workers", str(workers)])
        output = subprocess.check_output(command, text=True)
    lines = output.splitlines()
    required = {
        f"Certificate SHA-256 {digest}",
        f"exact maximum {target} verified upper bound {target}",
    }
    if not required.issubset(lines) or lines[-1] != "PASS":
        raise ArithmeticError(
            "The exhaustive upper proof does not attain the lower objective"
        )
    print(output, end="")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if (args.directory / "optimum.json").is_file():
        verify(args.source, args.directory, args.workers)
    else:
        values = {}
        for model in ("ordinary", "augmented"):
            directory = args.directory / model
            record = json.loads((directory / "optimum.json").read_bytes())
            if record["include_perturbation"] != (model == "augmented"):
                raise ValueError("Model selection and directory disagree")
            values[model] = verify(args.source, directory, args.workers)
        values["ordinary_minus_augmented"] = values["ordinary"] - values["augmented"]
        result = {key: str(value) for key, value in values.items()}
        if json.loads((args.directory / "comparison.json").read_bytes()) != result:
            raise ArithmeticError(
                "Stored comparison disagrees with the two verified optima"
            )
        print(json.dumps(result, indent=2))
