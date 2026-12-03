"""Check every exact Gram entry against the original signed square coordinates."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import independent_verify as v


def roots(n):
    triples = list(combinations(range(n), 3))
    forbidden = [
        sum(1 << triples.index(e) for e in combinations(four, 3))
        for four in combinations(range(n), 4)
    ]
    perm = [
        [triples.index(tuple(sorted(p[i] for i in e))) for e in triples]
        for p in permutations(range(n))
    ]
    return [
        r
        for r in range(1 << len(triples))
        if all(r & x != x for x in forbidden)
        and all(
            sum((r >> i & 1) << j for j, i in enumerate(move)) >= r for move in perm
        )
    ]


def signed_polynomial(row, step):
    # Encode the scalar product with (1, B, ..., B**(n-1)) by signed digits.
    size = (step + 7) // 8
    negative = int.from_bytes(
        b"".join(max(0, -x).to_bytes(size, "little") for x in row), "little"
    )
    positive = int.from_bytes(
        b"".join(max(0, x).to_bytes(size, "little") for x in row), "little"
    )
    return positive - negative


def audit(p):
    raw = p.read_bytes()
    digest = sha256(raw).hexdigest()
    c = json.loads(raw)
    del raw
    v.validate(c)
    expected = {
        (s, l, r, False)
        for s, l in [(0, 3), (1, 3), (2, 4), (3, 4), (4, 5), (1, 4), (3, 5), (5, 6)]
        for r in roots(s)
    }
    if any(b["second"] for b in c["blocks"]):
        expected.update((4, 5, r, True) for r in roots(4))
    reported = set()
    details = []
    total = 0
    weight_min = None
    for b in c["blocks"]:
        key = tuple(b[k] for k in ("s", "l", "root", "second"))
        assert key in expected and key not in reported
        reported.add(key)
        # Use the actual parallel Gram reconstruction used by the host verifier.
        ((factor, L, G),) = v.build_grams([b], 3)
        terms = b["terms"]
        n = len(b["flags"])
        total += len(terms)
        wmin = min(w for w, _ in terms)
        weight_min = wmin if weight_min is None else min(wmin, weight_min)
        # All scaled numerator coefficients have magnitude <= L*sum(w).
        # At a radix greater than twice the bound on the difference, equal
        # evaluations imply equal coefficients, including off-diagonal signs.
        bound = L * sum(w for w, _ in terms)
        step = 8 * max(1, ((4 * bound + 1).bit_length() + 7) // 8)
        expected_code = [0] * n
        for w, vec in terms:
            m = max(map(abs, vec))
            assert w > 0 and (L % (m * m) == 0)
            coefficient = w * (L // (m * m)) * signed_polynomial(vec, step)
            for i, x in enumerate(vec):
                if x:
                    expected_code[i] += coefficient * x
        for i, row in enumerate(G):
            assert len(row) == n and all(abs(x * factor) <= bound for x in row)
            assert signed_polynomial(row, step) * factor == expected_code[i], (key, i)
        details.append(
            dict(block=list(key), dimension=n, squares=len(terms), entries=n * n)
        )
    return dict(
        certificate_sha256=digest,
        stored_blocks=len(reported),
        model_blocks=len(expected),
        zero_blocks=sorted(expected - reported),
        checked_squares=total,
        minimum_integer_weight=weight_min,
        checked_matrix_entries=sum(b["entries"] for b in details),
        blocks=details,
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the audit with assertions enabled")
    p = ArgumentParser(description=__doc__)
    p.add_argument("certificate", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(audit(a.certificate), indent=2) + "\n")
