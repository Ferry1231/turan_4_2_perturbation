"""Check sign rejection, Jensen threshold scope and the original certificate hashes."""

import json
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import independent_verify as iv


def expect_rejection(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError("Expected checker rejection")


def run():
    records = {}
    for arm in ("without-root", "with-root"):
        source = (
            HERE.parent / "spectral-exchange-700/epochs-7" / arm / "certificate.json"
        )
        raw = source.read_bytes()
        cert = json.loads(raw)
        digest = sha256(raw).hexdigest()
        comparison = json.loads((source.parents[1] / "comparison.json").read_bytes())[
            arm.replace("-", "_")
        ]
        assert digest == comparison["sha256"]
        iv.validate(cert)
        coefficient = iv.jensen_check(cert)
        first = cert["blocks"][0]["terms"][0]
        w = first[0]
        for bad in (-w, 0):
            first[0] = bad
            expect_rejection(lambda: iv.validate(cert))
        first[0] = w
        cert["target"] = cert["aux"]
        if arm == "without-root":
            assert iv.jensen_check(cert) == 0
        else:
            expect_rejection(lambda: iv.jensen_check(cert))
        records[arm] = dict(
            sha256=digest,
            zero_and_negative_weights_rejected=True,
            jensen_coefficient=str(coefficient),
            at_auxiliary_target="accepted" if arm == "without-root" else "rejected",
        )
    return records


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the audit with assertions enabled")
    import contextlib

    with contextlib.redirect_stdout(sys.stderr):
        report = run()
    print(json.dumps(report, indent=2))
