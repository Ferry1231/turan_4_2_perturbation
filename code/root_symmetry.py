"""Separate invariant moment matrices on three labelled roots."""

from itertools import permutations

import numpy as np
from scipy import sparse


def sector_bases(actions):
    """Orthonormal columns for the trivial, sign and one standard component of S3."""
    moves = np.asarray(actions, dtype=np.int32)
    if moves.ndim != 2 or moves.shape[0] != 6:
        raise ValueError("Expected all six root permutations in lexicographic order")
    orders = list(permutations(range(3)))
    parity = [
        (-1) ** sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3))
        for p in orders
    ]
    flip = orders.index((1, 0, 2))
    dimension = moves.shape[1]
    sectors = [[], [], []]
    seen = set()
    for flag in range(dimension):
        if flag in seen:
            continue
        orbit = np.unique(moves[:, flag])
        seen.update(orbit)
        identity = np.eye(len(orbit), dtype=np.int64)
        group = identity[np.searchsorted(orbit, moves[:, orbit])]
        trivial = group.sum(axis=0)
        signed = np.tensordot(parity, group, axes=1)
        standard = 3 * (identity + group[flip]) - trivial
        for columns, projector in zip(sectors, (trivial, signed, standard)):
            local = []
            for column in projector.T:
                v = column.copy()
                for u in local:
                    v = (u @ u) * v - (u @ v) * u
                    divisor = np.gcd.reduce(np.abs(v))
                    if divisor:
                        v //= divisor
                if np.any(v):
                    local.append(v)
                    full = np.zeros(dimension)
                    full[orbit] = v / np.linalg.norm(v)
                    columns.append(full)
    # On the standard representation a 3-cycle minus its inverse exchanges
    # the two transposition eigenspaces and has square -3I. The invariant
    # moment operator has identical spectra on those two components.
    if len(sectors[0]) + len(sectors[1]) + 2 * len(sectors[2]) != dimension:
        raise ArithmeticError("Root symmetry dimensions do not cover the flag space")
    return tuple(sparse.csr_matrix(np.stack(cols, axis=1)) for cols in sectors if cols)


def independent_modes(matrix, bases):
    """Return one orthonormal set of lifted modes per multiplicity space."""
    eigenvalues, vectors = [], []
    for basis in bases:
        left = basis.T @ matrix
        reduced = basis.T @ left.T
        values, modes = np.linalg.eigh(reduced)
        eigenvalues.extend(values)
        vectors.append((basis @ modes).T)
    order = np.argsort(eigenvalues, kind="stable")
    return np.asarray(eigenvalues)[order], np.vstack(vectors)[order]
