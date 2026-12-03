"""Score one retained ordinary square on every declared host using integer root counts."""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from math import factorial
from pathlib import Path
from tempfile import TemporaryDirectory

from check_full_spectrum import family_plan
from independent_verify import read_distribution


def audit(checkpoint, declared, distribution, index):
    raw = (checkpoint / "state.json").read_bytes()
    capture = json.loads((checkpoint / "capture.json").read_bytes())
    digest = sha256(raw).hexdigest()
    if capture["state_sha256"] != digest:
        raise ValueError("Incorrect retained state")
    state = json.loads(raw, parse_float=Fraction)
    if not 0 <= index < len(state["directions"]):
        raise ValueError("Expected a retained square index")
    (root_size, size, root, second), vector = state["directions"][index]
    if second or not isinstance(vector, list) or not vector or not all(type(x) is int for x in vector):
        raise ValueError("Expected an individual ordinary integer square direction")
    blocks, actions, lookup, plans, events = family_plan(root_size, size, False)
    position, = [j for j, block in enumerate(blocks) if block["root"] == root]
    if len(vector) != len(blocks[position]["flags"]):
        raise ValueError("Incorrect flag dimension")
    norm = max(map(abs, vector)) ** 2
    trace = Fraction(sum(x*x for x in vector), norm)
    divisor = events * factorial(root_size) * norm

    @lru_cache(None)
    def entry(i, j):
        return sum(vector[p[i]] * vector[p[j]] for p in actions[position])

    def numerator(mask):
        total = 0
        for maps, pairs, _ in plans:
            first = lookup[maps[0](mask)]
            if first >> 12 != position:
                continue
            ids = [first] + [lookup[project(mask)] for project in maps[1:]]
            if any(i >> 12 != position for i in ids):
                raise ArithmeticError("Inconsistent labelled root")
            for a, b in pairs:
                i, j = ids[a] & 4095, ids[b] & 4095
                total += entry(min(i, j), max(i, j))
        return total

    raw = declared.read_bytes()
    masks = json.loads(raw)
    if masks != sorted(set(masks)):
        raise ValueError("Expected increasing declared host masks")
    rows, masses, _, witness = read_distribution(distribution)
    weights = {h: w for (h, _), w in zip(rows, masses, strict=True)}
    if min(masses) < 0 or sum(masses) != 1 or not weights.keys() <= set(masks):
        raise ValueError("Expected a probability distribution on the declared hosts")
    negative, positive = [], []
    value = Fraction()
    for h in masks:
        n = numerator(h)
        if n < 0:
            negative.append((h, n))
        elif n > 0:
            positive.append(h)
        value += n * weights.get(h, 0)
    value /= divisor
    return dict(state_sha256=digest, declared_sha256=sha256(raw).hexdigest(),
                distribution_sha256=witness, column=index, block=[root_size, size, root, False],
                declared_hosts=len(masks), positive_hosts=len(positive), negative_hosts=len(negative),
                zero_hosts=len(masks)-len(negative)-len(positive),
                negative_host_values=[[h, str(Fraction(n, divisor))] for h, n in negative],
                positive_mass=str(sum(weights.get(h, 0) for h in positive)),
                negative_mass=str(sum(weights.get(h, 0) for h, _ in negative)),
                expectation=str(value), trace=str(trace),
                required_trace_slack=str(max(0, -value * Fraction(state["trace_limit"]) / trace)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "declared", "distribution"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("--archive", type=Path, nargs=2, metavar=("PROOF", "EXCHANGE"))
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        checkpoint = args.checkpoint
        if args.archive:
            from check_working_optimum import restore_exchange
            checkpoint = Path(temp)
            restore_exchange(args.checkpoint, *args.archive, checkpoint)
        print(json.dumps(audit(checkpoint, args.declared, args.distribution, args.index), indent=2))
