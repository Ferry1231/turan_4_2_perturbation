"""Challenge the exhaustive verifier with a target one integer unit below its maximum."""

import argparse
import json
import re
import subprocess
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


def challenge(proof, workers):
    raw = (proof / "certificate.json").read_bytes()
    digest = sha256(raw).hexdigest()
    log = (proof / "verification.log").read_text().splitlines()
    if log[-1:] != ["PASS"] or f"Certificate SHA-256 {digest}" not in log:
        raise ValueError("Missing successful proof for the original certificate")
    maximum = Fraction(
        next(line.split()[2] for line in log if line.startswith("exact maximum "))
    )
    mask = int(next(line.split()[-1] for line in log if "maximizer mask " in line))
    unit = Fraction(1, maximum.denominator)
    target = maximum - unit
    cert = json.loads(raw)
    if not 0 < target < maximum <= Fraction(*cert["target"]):
        raise ValueError("Unexpected challenge target")
    cert["target"] = [target.numerator, target.denominator]
    verifier = Path(__file__).resolve().parents[1] / "independent_verify.py"
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "challenge.json"
        path.write_text(json.dumps(cert, separators=(",", ":")))
        result = subprocess.run(
            [
                sys.executable,
                "-IB",
                str(verifier),
                str(path),
                "--workers",
                str(workers),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    error = re.fullmatch(
        r"ArithmeticError: Target exceeded on host (\d+) by (\d+/\d+)",
        result.stderr.splitlines()[-1] if result.stderr else "",
    )
    if (
        result.returncode != 1
        or error is None
        or int(error[1]) != mask
        or Fraction(error[2]) != unit
        or "PASS" in result.stdout.splitlines()
    ):
        raise RuntimeError(
            f"Expected the precise target rejection. Output: {result.stdout} {result.stderr}"
        )
    return {
        "certificate_sha256": digest,
        "original_maximum": str(maximum),
        "original_maximizer": mask,
        "challenged_target": str(target),
        "rejected_on_host": int(error[1]),
        "exact_excess": str(unit),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(challenge(args.proof, args.workers), indent=2))
