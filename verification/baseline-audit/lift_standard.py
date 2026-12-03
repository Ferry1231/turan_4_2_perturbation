"""Check the sampling coefficients for lifting shorter ordinary squares to order seven."""

from collections import Counter
from itertools import combinations, permutations
import json
from math import factorial, perm


def check(source, target):
    s, l = source
    S, L = target
    k, K = l - s, L - S
    assert S >= s and K >= k and S + 2*K == 7
    # A root label remains fixed. Private vertices of the two flags are sampled
    # independently within their respective, disjoint sets of extension labels.
    selectors = [tuple(range(s)) + p + q
                 for p in permutations(range(S, L), k)
                 for q in permutations(range(L, 7), k)]
    inherited = Counter(tuple(order[i] for i in sel)
                        for order in permutations(range(7)) for sel in selectors)
    assert len(inherited) == perm(7, s+2*k)
    multiplicity, = set(inherited.values())
    assert multiplicity*len(inherited) == factorial(7)*len(selectors)
    # Root indicators partition the seven-vertex samples by their labelled
    # larger root. Enumerate every legal root and its restriction to the prefix.
    triples = list(combinations(range(S), 3))
    deleted = [sum(1 << triples.index(t) for t in combinations(four, 3))
               for four in combinations(range(S), 4)]
    prefix = [triples.index(t) for t in combinations(range(s), 3)]
    types = Counter()
    for root in range(1 << len(triples)):
        if all(root & forbidden != forbidden for forbidden in deleted):
            old = sum(((root >> pos) & 1) << i for i, pos in enumerate(prefix))
            types[old] += 1
    return dict(source=list(source), target=list(target), old_order=s+2*k,
                ordered_source_embeddings=len(inherited), multiplicity=multiplicity,
                private_choices_per_target_embedding=len(selectors),
                labelled_root_extensions=dict(sorted(types.items())))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    pairs = [((0, 3), (1, 4)), ((1, 3), (1, 4)), ((2, 4), (3, 5)),
             ((3, 4), (3, 5)), ((4, 5), (5, 6))]
    print(json.dumps([check(source, target) for source, target in pairs], indent=2))
