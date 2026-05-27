"""Spectral diagnostics for locating the order/chaos (parametric) edge.

The level-spacing ratio ``<r>`` distinguishes integrable (Poisson) from quantum
chaotic (Wigner-Dyson) spectra without spectral unfolding (Atas et al., PRL
110, 084101 (2013)). Reference mean values:

    Poisson  ~ 0.386     (integrable)
    GOE      ~ 0.536     (chaotic, real-symmetric H -- our case)
    GUE      ~ 0.603     (chaotic, complex H -- e.g. SYK)

Caveat: ``<r>`` is only meaningful *within a single symmetry sector*. Mixing
sectors (or near-degeneracies from symmetry) biases the statistic toward
Poisson, so for a symmetric geometry restrict ``H`` to a symmetry block first.
At four superatoms (16 states) the statistic is a soft indicator, not a sharp
transition; it sharpens for larger grids.
"""

import numpy as np

POISSON = 0.38629
GOE = 0.53590
GUE = 0.60266


def level_spacing_ratio(H, tol=1e-9):
    """Mean consecutive level-spacing ratio ``<r>`` of a Hermitian matrix ``H``.

    ``r_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1})`` with ``s_n`` the gaps between
    sorted eigenvalues. Near-degenerate gaps (below ``tol``) are dropped.
    """
    E = np.linalg.eigvalsh(np.asarray(H))
    s = np.diff(np.sort(E.real))
    s = s[s > tol]
    if len(s) < 2:
        return float("nan")
    r = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])
    return float(np.mean(r))
