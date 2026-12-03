"""Exhaust every legal labelled flag and check dispatch to recorded or zero blocks."""

from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import independent_verify as v


def audit(folder, arm):
    raw = (folder / "certificate.json").read_bytes()
    cert = json.loads(raw)
    digest = sha256(raw).hexdigest()
    source = (folder / "candidate.json").read_bytes()
    provenance = json.loads((folder / "provenance.json").read_bytes())
    assert (
        digest == provenance["certificate_sha256"]
        and sha256(source).hexdigest() == provenance["source_sha256"]
    )
    groups = v.group_blocks(cert)
    order = [b for blocks in groups.values() for b in blocks]

    def key(b):
        return b["s"], b["l"], b["root"], b["second"]

    index = {key(b): i for i, b in enumerate(order)}
    candidate = json.loads(source)
    dropped = defaultdict(Fraction)
    for block, vector, w in candidate["terms"]:
        if tuple(block) not in index:
            dropped[tuple(block), tuple(vector)] += Fraction(w)
    assert all(round(w * cert["den"]) == 0 for w in dropped.values())
    _, plans, _ = v.build(cert, 6)
    mappings = dict(zip(groups, plans))
    families = [
        (s, l, False)
        for s, l in ((0, 3), (1, 3), (2, 4), (3, 4), (4, 5), (1, 4), (3, 5), (5, 6))
    ]
    if arm == "with-root":
        families.append((4, 5, True))
    by_family = []
    for s, l, second in families:
        group = (s, l, second)
        triples = list(combinations(range(l), 3))
        root_edges = list(combinations(range(s), 3))
        forbidden = [
            sum(1 << triples.index(t) for t in combinations(c, 3))
            for c in combinations(range(l), 4)
        ]
        rootbits = [triples.index(e) for e in root_edges]
        orders = [
            [root_edges.index(tuple(sorted(p[i] for i in t))) for t in root_edges]
            for p in permutations(range(s))
        ]
        rootcanon = [
            min(sum((r >> i & 1) << j for j, i in enumerate(move)) for move in orders)
            for r in range(1 << len(rootbits))
        ]
        lookup = mappings[group][0] if group in mappings else None
        represented = omitted = 0
        indices = defaultdict(set)
        for h in range(1 << len(triples)):
            if any(h & f == f for f in forbidden):
                continue
            physical_root = sum((h >> p & 1) << i for i, p in enumerate(rootbits))
            b = index.get((s, l, rootcanon[physical_root], second))
            code = lookup[h] if lookup is not None else -1
            if b is None:
                assert code == -1
                omitted += 1
            else:
                assert (
                    code >= 0
                    and code >> 12 == b
                    and (code & 4095) < len(order[b]["flags"])
                )
                indices[b].add(code & 4095)
                represented += 1
        for b in groups.get(group, []):
            assert indices[index[key(b)]] == set(range(len(b["flags"])))
        by_family.append(
            dict(
                family=group,
                legal_labelled_flags=represented + omitted,
                matched_nonzero=represented,
                matched_zero=omitted,
            )
        )
    return dict(
        certificate_sha256=digest,
        raw_candidate_sha256=provenance["source_sha256"],
        candidate_directions_in_zero_blocks=len(dropped),
        families=by_family,
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    folder = Path(sys.argv[1])
    arm = folder.name
    Path(sys.argv[2]).write_text(json.dumps(audit(folder, arm), indent=2) + "\n")
