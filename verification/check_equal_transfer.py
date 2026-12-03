"""Verify a mass transfer between two legal hosts with identical edge and degree rows."""

import argparse
import json
from pathlib import Path

from check_block_rescaling import degree_coefficient
from independent_verify import read_distribution


def probability(path):
    rows, masses, _, digest = read_distribution(path)
    if min(masses) < 0 or sum(masses) != 1:
        raise ValueError("Expected a probability distribution")
    return {host: mass for (host, _), mass in zip(rows, masses, strict=True)}, digest


def check(source, updated):
    old, source_digest = probability(source)
    new, updated_digest = probability(updated)
    changes = {h: new.get(h, 0) - old.get(h, 0) for h in old.keys() | new.keys()}
    donor, = [h for h, delta in changes.items() if delta < 0]
    recipient, = [h for h, delta in changes.items() if delta > 0]
    amount = changes[recipient]
    if amount != old[donor] or amount != -changes[donor]:
        raise ValueError("The entire donor mass must move to the recipient")
    degree = degree_coefficient(donor)
    if donor.bit_count() != recipient.bit_count() or degree != degree_coefficient(recipient):
        raise ValueError("The transferred hosts have different edge or degree rows")
    return dict(source_sha256=source_digest, distribution_sha256=updated_digest, donor=donor,
                recipient=recipient, transferred_mass=str(amount), edge_count=donor.bit_count(),
                degree=str(degree))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("updated", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.source, args.updated), indent=2))
