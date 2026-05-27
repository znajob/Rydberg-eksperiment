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
import scipy.sparse as sp

POISSON = 0.38629
GOE = 0.53590
GUE = 0.60266


def _dense_real(H):
    """Return ``H`` as a dense real array.

    The Rydberg Hamiltonian is real symmetric (only sigma^x and diagonal
    terms), so we keep the real part. For a sparse ``H`` the real part is
    densified directly, never forming the (twice as large) complex matrix --
    e.g. a 4x4 grid gives a 65536x65536 real array (~34 GB) rather than 68 GB.
    """
    if sp.issparse(H):
        return np.asarray(H.real.todense())
    H = np.asarray(H)
    return H.real if np.iscomplexobj(H) else H


def _r_from_levels(E, tol):
    s = np.diff(np.sort(np.asarray(E, dtype=float)))
    s = s[s > tol]
    if len(s) < 2:
        return float("nan")
    r = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])
    return float(np.mean(r))


def level_spacing_ratio(H, tol=1e-9):
    """Mean consecutive level-spacing ratio ``<r>`` of a Hermitian matrix ``H``.

    ``r_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1})`` with ``s_n`` the gaps between
    sorted eigenvalues. Near-degenerate gaps (below ``tol``) are dropped.
    Accepts dense or sparse ``H``; the full spectrum is obtained by a dense
    real-symmetric diagonalisation, the binding cost at large grids (one
    ``eigvalsh`` of dimension ``2**(n*m)`` -- e.g. ~34 GB / hours at 4x4). Use
    :func:`level_spacing_ratio_interior` to avoid full diagonalisation there.
    """
    return _r_from_levels(np.linalg.eigvalsh(_dense_real(H)), tol)


def level_spacing_ratio_interior(H, k=400, sigma=None, tol=1e-9):
    """``<r>`` from ``k`` consecutive interior eigenvalues via shift-invert.

    For large sparse ``H`` where full diagonalisation is infeasible (e.g. a 4x4
    grid, dimension 65536), the bulk spacing ratio only needs a block of
    consecutive levels. ``scipy.sparse.linalg.eigsh`` with ``sigma`` returns the
    ``k`` eigenvalues nearest the spectral centre -- a contiguous interior block,
    exactly the chaotic-vs-integrable diagnostic, at a small fraction of the
    cost. The ratio statistic needs no spectral unfolding over such a narrow
    window. ``H`` is treated as real (the Rydberg Hamiltonian is real symmetric).
    """
    from scipy.sparse.linalg import eigsh

    Hs = sp.csr_matrix(H) if not sp.issparse(H) else H
    Hs = Hs.real.tocsc()
    if sigma is None:
        sigma = float(Hs.diagonal().sum() / Hs.shape[0])
    E = eigsh(Hs, k=k, sigma=sigma, which="LM", return_eigenvectors=False)
    return _r_from_levels(E, tol)
