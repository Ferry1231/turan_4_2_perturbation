"""Recover nonnegative host weights of total mass one from a signed mixture."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import lcm
from pathlib import Path


def rationalize(manifest):
    recipe = json.loads(manifest.read_bytes())
    places = recipe["decimal_places"]
    if type(places) is not int or places < 1:
        raise ValueError("Expected a positive number of decimal places")
    sources = []
    for item in recipe["sources"]:
        raw = (manifest.parent / item["file"]).read_bytes()
        if sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"Source hash mismatch in {item['file']}")
        rows = json.loads(raw)
        weights = {}
        for host, mass in rows:
            if type(host) is not int or not 0 <= host < 1 << 35 or host in weights:
                raise ValueError("Expected distinct seven-vertex masks in each source")
            if not isinstance(mass, str):
                raise ValueError("Expected rational host weights as strings")
            weights[host] = max(0, Fraction(mass))
        if not isinstance(item["coefficient"], str):
            raise ValueError("Expected a rational mixture coefficient as a string")
        denom = lcm(*(v.denominator for v in weights.values()))
        counts = {h: w.numerator * (denom // w.denominator) for h, w in weights.items()}
        total = sum(counts.values())
        if total <= 0:
            raise ValueError("An input distribution has no positive mass")
        sources.append((Fraction(item["coefficient"]) / total, counts))

    common = lcm(*(v.denominator for v, _ in sources))
    mixed = defaultdict(int)
    for coefficient, counts in sources:
        scale = coefficient.numerator * (common // coefficient.denominator)
        for h, n in counts.items():
            mixed[h] += scale * n
    positive = {h: n for h, n in mixed.items() if n > 0}
    total = sum(positive.values())
    if total == 0:
        raise ValueError("The mixture has no positive mass")
    unit = 10**places
    counts = {}
    remainders = []
    for h, n in positive.items():
        counts[h], remainder = divmod(unit * n, total)
        remainders.append((-remainder, h))
    # Largest remainders preserve unit mass. Equal remainders go to smaller masks.
    for _, h in sorted(remainders)[:unit - sum(counts.values())]:
        counts[h] += 1
    result = []
    for h, n in sorted(counts.items()):
        if n:
            whole, part = divmod(n, unit)
            result.append([h, f"{whole}.{part:0{places}d}"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = rationalize(args.manifest)
    args.output.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
