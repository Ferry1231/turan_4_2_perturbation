"""Test the exact expectation of every individual ordinary certificate square on one host law."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_block_rescaling import degree_coefficient
from check_full_spectrum import family_counts, root_matrix
from check_working_columns import QuadraticForm
from independent_verify import read_distribution, validate


def check(proof, distribution, pairing=None, ablate_root=False):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    raw = proof.read_bytes()
    digest = sha256(raw).hexdigest()
    cert = json.loads(raw)
    validate(cert)
    rows, weights, denominator, witness_digest = read_distribution(distribution)
    augmented = any(b["second"] for b in cert["blocks"])
    if min(weights) < 0 or sum(weights) != 1 or augmented != ablate_root:
        raise ValueError("Incorrect certificate arm or invalid probability mass")
    units = [(h, int(w * denominator)) for (h, _), w in zip(rows, weights, strict=True)]
    density = Fraction(sum(n * h.bit_count() for h, n in units), 35 * denominator)
    station = sum(n * degree_coefficient(h) for h, n in units) / denominator
    if ablate_root and station:
        raise ValueError("Nonzero degree expectation in the stationary root ablation")
    blocks = {(b["s"], b["l"], b["root"]): b for b in cert["blocks"] if not b["second"]}
    results = []
    for s, size in sorted({(s, size) for s, size, _ in blocks}):
        types, actions, counts, divisor = family_counts(s, size, units, denominator, False)
        for spec, aut, entries in zip(types, actions, counts, strict=True):
            key = (s, size, spec["root"])
            if key not in blocks:
                continue
            block = blocks[key]
            if spec["flags"] != block["flags"]:
                raise ValueError("Mismatched flag coordinates")
            moment = QuadraticForm(root_matrix(spec, aut, entries))
            values = [Fraction(moment.evaluate(v), max(map(abs, v))**2 * divisor)
                      for _, v in block["terms"]]
            weighted = sum(w * value for (w, _), value in zip(block["terms"], values, strict=True)) / cert["den"]
            results.append(dict(block=list(key), squares=len(values), negative=sum(v < 0 for v in values),
                                zero=values.count(0), minimum=str(min(values)), weighted_mean=str(weighted)))
    if len(results) != len(blocks):
        raise ValueError("Missing ordinary root")
    if pairing is not None:
        text = pairing.read_text()
        if not text.startswith("Certificate SHA-256 " + digest + "\n"):
            raise ValueError("Pairing proof used a different certificate")
        data, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
        expected = {tuple(b[x] for x in ("s", "l", "root")): b["value"] for b in data["block_pairings"] if not b["second"]}
        if (expected != {tuple(b["block"]): b["weighted_mean"] for b in results}
                or data["distribution_sha256"] != witness_digest or Fraction(data["density"]) != density
                or Fraction(data["stationarity_contribution"]) != Fraction(cert["stationarity"], cert["den"]) * station):
            raise ArithmeticError("Individual square moments disagree with the independent all-block scorer")
    negative = sum(b["negative"] for b in results)
    report = dict(certificate_sha256=digest, distribution_sha256=witness_digest, support=len(units),
                density=str(density), stationarity=str(station), squares=sum(b["squares"] for b in results),
                negative=negative, rescaling_lower_bound=str(density) if negative == 0 else None, blocks=results)
    if ablate_root:
        report["stationarity_enforced"] = True
        report["removed_perturbation_squares"] = sum(len(b["terms"]) for b in cert["blocks"] if b["second"])
        report["augmented_target"] = str(Fraction(*cert["target"]))
        report["guaranteed_gain_over_augmented_target"] = str(density - Fraction(*cert["target"])) if not negative else None
        if pairing is not None:
            second = [b for b in data["block_pairings"] if b["second"]]
            contribution = sum(Fraction(b["value"]) for b in second)
            ordinary = sum(Fraction(b["weighted_mean"]) for b in results)
            target = Fraction(*cert["target"])
            if (len(second) != sum(b["second"] for b in cert["blocks"])
                    or contribution != Fraction(data["perturbation_square_contribution"])
                    or ordinary != Fraction(data["ordinary_square_contribution"])
                    or target - density - ordinary - contribution != Fraction(data["average_host_slack"])
                    or target < density + ordinary + contribution):
                raise ArithmeticError("The root-ablation decomposition failed")
            report["perturbation_pairings"] = second
            report["weighted_perturbation_mean"] = str(contribution)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("distribution", type=Path)
    parser.add_argument("--pairing", type=Path)
    parser.add_argument("--above", type=Fraction, help="Require the certified lower bound to exceed this threshold.")
    parser.add_argument("--ablate-root", action="store_true", help="Require exact degree stationarity and check the ordinary squares of the augmented source.")
    args = parser.parse_args()
    report = check(args.certificate, args.distribution, args.pairing, args.ablate_root)
    print(json.dumps(report, indent=2))
    if report["negative"]:
        raise SystemExit(f'{report["negative"]} individual square expectations are negative')
    if args.above is not None and Fraction(report["density"]) <= args.above:
        raise SystemExit("The lower witness does not exceed the requested density")
