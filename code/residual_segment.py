"""Minimize the measured full SDP residual along one proposed probability step."""

import numpy as np
from scipy.linalg import eigh


def minimize_segment(evaluate, max_queries=16):
    """Bracket the minimum of a convex function using its supporting lines."""
    left, right = 0.0, 1.0
    lo, dlo = evaluate(left)
    hi, dhi = evaluate(right)
    tangents = [(left, lo, dlo), (right, hi, dhi)]
    best, step = min((lo, left), (hi, right))
    lower = 0.0
    calls = 2
    for _ in range(max_queries - 2):
        if dlo >= 0 or dhi <= 0:
            lower = best
            break
        # The two supporting lines meet between the current endpoints.
        middle = (lo - hi + right * dhi - left * dlo) / (dhi - dlo)
        middle = float(np.clip(middle, left, right))
        lower = max(lower, lo + dlo * (middle - left), hi + dhi * (middle - right))
        if best - lower <= max(2e-13, 1e-5 * best):
            break
        if middle == left or middle == right:
            break
        val, slope = evaluate(middle)
        tangents.append((middle, val, slope))
        calls += 1
        if val < best:
            best, step = val, middle
        if slope > 0:
            right, hi, dhi = middle, val, slope
        elif slope < 0:
            left, lo, dlo = middle, val, slope
        else:
            lower = best
            break
    if lower > best + 2e-12:
        raise ArithmeticError("The supporting lines crossed the measured minimum")
    preset = (0.0, 0.05, 0.15, 0.35, 0.60, 0.85, 1.0)
    grid_lower = min(max(f + g * (t - u) for u, f, g in tangents) for t in preset)
    return step, {
        "fraction": step,
        "queries": calls,
        "upper": best,
        "lower": min(lower, best),
        "preset_grid_lower": max(0.0, grid_lower),
    }


def choose_step(
    model,
    operators,
    start,
    end,
    working,
    moments,
    required,
    pairing=None,
    slack=None,
    kernel=None,
    density_tests=(),
):
    """Include every physical block, working cut and scalar residual on the segment."""
    delta = end - start
    # Components of a maximum of affine functions, including absolute values.
    values = [-(working @ start), -start, np.zeros(1)]
    slopes = [-(working @ delta), -delta, np.zeros(1)]
    absolute = [(moments @ start - required, moments @ delta)]
    if pairing is not None:
        absolute.append((np.atleast_1d(slack @ start), np.atleast_1d(slack @ delta)))
    if kernel is not None:
        absolute.append((kernel @ start, kernel @ delta))
    if len(density_tests):
        density = np.array(density_tests)
        absolute.append((density @ start, density @ delta))
    for value, direction in absolute:
        values.extend((value, -value))
        slopes.extend((direction, -direction))
    offsets, directions = np.concatenate(values), np.concatenate(slopes)
    blocks = np.zeros(0) if pairing is None else pairing @ start
    block_slopes = np.zeros(0) if pairing is None else pairing @ delta
    spectra = {}
    for key, spec in model.blocks.items():
        norm = spec["norm"] / spec["sizes"]
        table = operators[key].T
        initial = (table @ start) * norm
        change = (table @ delta) * norm
        spectra[key] = (initial, change, spec["inv"])

    endpoint = {}
    eigen_calls = 0

    def evaluate(t):
        nonlocal eigen_calls
        tests = offsets + t * directions
        index = np.argmax(tests)
        value, slope = tests[index], directions[index]
        means = blocks + t * block_slopes
        l1 = abs(means).sum()
        if l1 > value:
            value, slope = l1, np.sign(means) @ block_slopes
        if 0 < t < 1:
            # Convexity of -lambda_min bounds each interior value from above.
            ceiling = {
                k: (1 - t) * endpoint[0][k] + t * endpoint[1][k] for k in spectra
            }
            keys = sorted(ceiling, key=ceiling.get, reverse=True)
        else:
            keys = spectra
            endpoint[t] = {}
        for key in keys:
            if 0 < t < 1 and ceiling[key] < value - 2e-13:
                break
            initial, change, inv = spectra[key]
            matrix = (initial + t * change)[inv]
            eigen, vectors = eigh(
                matrix, subset_by_index=(0, 0), driver="evr", check_finite=False
            )
            eigen_calls += 1
            negative = -eigen[0]
            if t in (0, 1):
                endpoint[t][key] = negative
            if negative > value:
                vector = vectors[:, 0]
                # Any minimizing eigenvector supplies a subgradient at a multiple eigenvalue.
                value, slope = negative, -(vector @ change[inv] @ vector)
        return float(value), float(slope)

    step, stats = minimize_segment(evaluate)
    stats["block_eigensolves"] = eigen_calls
    return step, stats
