"""Locate a failure of the fixed certificate without STATION on weighted Turan constructions."""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from math import comb
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from four_color_bounds import prepare_scorer, verifier
from blowups import block_value, edge, mask
from check_block_rescaling import degree_coefficient


def evaluate(coefficients, t):
    result = 0
    for coefficient in reversed(coefficients):
        result = result*t + coefficient
    return result


def class_moments(t):
    weights = (F(1, 3)+t, F(1, 3)-t, F(1, 3))
    degrees = [sum(weights[j]*weights[k]*edge("turan", i, j, k)
                   for j, k in product(range(3), repeat=2)) for i in range(3)]
    density = sum(w*d for w, d in zip(weights, degrees))
    station = -3*sum(w*(d-density)**2 for w, d in zip(weights, degrees))
    return density, station


def audit(certificate, workers):
    raw = certificate.read_bytes()
    cert = json.loads(raw)
    assert all(not block["second"] for block in cert["blocks"])
    gamma = F(cert["stationarity"], cert["den"])
    target = F(*cert["target"])
    assert gamma > 0
    prepare_scorer(cert, workers)
    ordinary, station, density = ([F()] * 8 for _ in range(3))
    for sequence in combinations_with_replacement(range(3), 7):
        host = mask("turan", sequence)
        a, b = sequence.count(0), sequence.count(1)
        ways = comb(7, a)*comb(7-a, b)
        st = degree_coefficient(host)
        full = F(verifier.score(host)[0], verifier.COMMON)
        assert full <= target
        # Probability of this color multiset equals ways*(1+3t)^a*(1-3t)^b/3^7.
        for i, j in product(range(a+1), range(b+1)):
            weight = F(ways*comb(a, i)*comb(b, j)*3**i*(-3)**j, 3**7)
            ordinary[i+j] += weight*(full-gamma*st)
            station[i+j] += weight*st
            density[i+j] += weight*F(host.bit_count(), 35)
    # Degree and density computations in color space and host space must agree
    # as polynomials of degree at most seven. Eight distinct points suffice.
    for k in range(8):
        t = F(k, 10000)
        assert (evaluate(density, t), evaluate(station, t)) == class_moments(t)
    assert density == [F(5, 9), 0, -2, -3, 0, 0, 0, 0]
    cutoff = F(1, 1000)
    assert ordinary[1] == 0
    derivative_bound = 2*ordinary[2]-sum(k*abs(ordinary[k])*cutoff**(k-2) for k in range(3, 8))
    assert derivative_bound > 0
    # The derivative divided by t is positive throughout (0, cutoff].
    scale = 10**16
    low, high = 0, int(cutoff*scale)
    assert evaluate(ordinary, 0) < target < evaluate(ordinary, cutoff)
    while high-low > 1:
        mid = (high+low)//2
        if evaluate(ordinary, F(mid, scale)) <= target:
            low = mid
        else:
            high = mid
    def example(t):
        correction = gamma*evaluate(station, t)
        removed = evaluate(ordinary, t)
        assert 0 < F(high, scale) < t and removed+correction <= target < removed
        example_density, example_station = class_moments(t)
        n, d = t.as_integer_ratio()
        masses = (d+3*n, d-3*n, d)
        direct = sum(block_value(b, "turan", (0, 1, 2), None, cert["den"], masses)
                     for b in cert["blocks"])
        assert example_density + direct == removed and gamma*example_station == correction
        return dict(t=str(t), density=str(example_density), stationarity=str(example_station),
                    direct_ordinary_square_sum=str(direct), full_score=str(removed+correction),
                    station_free_score=str(removed), excess_over_target=str(removed-target))

    near_balanced = example(F(1, 10**6))
    above_benchmark = example(F(7, 10000))
    assert F(above_benchmark["station_free_score"]) > F(55753, 100000)
    assert F(5, 9) - F(above_benchmark["density"]) < F(1, 10**6)
    # The conditional 9/16-h color kernel at t=0 has minimum eigenvalue 1/48.
    # Each entry changes by at most |t| since two class masses move oppositely.
    balanced = [[F(9, 16)-sum(F(edge("turan", i, j, z), 3) for z in range(3))
                 for j in range(3)] for i in range(3)]
    assert all(balanced[i][j] == (F(11, 48) if i == j else F(-5, 48))
               for i, j in product(range(3), repeat=2))
    kernel_bound = F(1, 48)-3*cutoff
    assert kernel_bound > 0
    return dict(certificate_sha256=sha256(raw).hexdigest(), target=str(target),
                class_weights=["1/3+t", "1/3-t", "1/3"], stationarity_multiplier=str(gamma),
                density_polynomial=list(map(str, density)), stationarity_polynomial=list(map(str, station)),
                station_free_score_polynomial=list(map(str, ordinary)), monotonicity_interval_end=str(cutoff),
                derivative_divided_by_t_lower_bound=str(derivative_bound),
                color_kernel_eigenvalue_lower_bound=str(kernel_bound),
                last_grid_point_satisfying_bound=str(F(low, scale)),
                first_grid_point_violating_bound=str(F(high, scale)), grid_width=str(F(1, scale)),
                example=near_balanced, above_published_benchmark=above_benchmark)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(audit(args.certificate, args.workers), indent=2))
