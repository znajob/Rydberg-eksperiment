"""Grid geometry and van der Waals interaction matrix.

Sites of an ``n x m`` grid are laid out with row spacing ``a`` (along x) and
column spacing ``b`` (along y). Site index follows row-major order,
``index = row * m + col``. For the experimentally relevant 2x2 case this gives
the rectangle with edges ``a``, ``b`` and diagonal ``sqrt(a^2 + b^2)``.
"""

import numpy as np


def grid_positions(n, m, a, b):
    """Return the ``(n*m, 2)`` array of site positions (row-major order)."""
    rows = np.arange(n) * a
    cols = np.arange(m) * b
    xx, yy = np.meshgrid(rows, cols, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()])


def distance_matrix(positions):
    """Pairwise Euclidean distances; diagonal is zero."""
    diff = positions[:, None, :] - positions[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def interaction_matrix(positions, C6):
    """Symmetric van der Waals interaction matrix ``V_ij = C6 / r_ij^6``.

    The diagonal (self-interaction) is set to zero.
    """
    d = distance_matrix(positions)
    V = np.zeros_like(d)
    off = ~np.eye(len(positions), dtype=bool)
    V[off] = C6 / d[off] ** 6
    return V
