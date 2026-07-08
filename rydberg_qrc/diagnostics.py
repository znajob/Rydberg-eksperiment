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


def _jackson_damping(degree):
    """Jackson kernel damping factors g_0..g_degree (suppress Gibbs ringing)."""
    Np = degree + 1
    k = np.arange(degree + 1)
    return ((Np - k) * np.cos(np.pi * k / Np)
            + np.sin(np.pi * k / Np) / np.tan(np.pi / Np)) / Np


def _indicator_cheb_coeffs(a, b, degree):
    """Chebyshev coefficients of the indicator of ``[a, b] subset [-1, 1]``."""
    k = np.arange(degree + 1)
    ca, cb = np.arccos(np.clip(a, -1, 1)), np.arccos(np.clip(b, -1, 1))
    c = np.empty(degree + 1)
    c[0] = (ca - cb) / np.pi
    c[1:] = 2.0 / (np.pi * k[1:]) * (np.sin(k[1:] * ca) - np.sin(k[1:] * cb))
    return c


def interior_eigvals_chebyshev(H, n_levels=300, center=None, degree=None,
                               oversample=2.0, n_iter=1, seed=0):
    """Interior eigenvalues near the spectral centre via a Chebyshev filter.

    Uses only sparse matrix-vector products -- no factorization and no dense
    matrix -- so it is fast and memory-light even at 4x4 (where shift-invert's
    fill-in and the dense ~68 GB matrix are both prohibitive). A Jackson-damped
    Chebyshev polynomial approximating the indicator of an energy window is
    applied to a block of random vectors; a Rayleigh-Ritz step then yields the
    eigenvalues in the window. The window is sized from the (Gaussian) bulk
    density of states to capture about ``n_levels`` central eigenvalues.

    .. warning::
       **Not reliable for level-SPACING statistics.** The Rayleigh-Ritz values
       carry residual errors, and the softened filter edges admit spurious
       levels, both of order the mean level spacing — exactly the scale the
       ``<r>`` statistic probes. In practice this pins ``<r>`` near the GOE
       value regardless of the true statistics (the saved 4x4 points in
       ``notebooks/level_statistics.npz`` are flat at 0.535-0.548 across the
       whole C6 range while the exact 2x2/3x3 curves fall to 0.31-0.38, and
       should be considered invalid). Use the filtered eigenvalues for density
       -of-states purposes only; for ``<r>`` at large grids use
       :func:`level_spacing_ratio_interior` (shift-invert, exact interior
       eigenvalues) where memory permits.
    """
    from scipy.sparse.linalg import eigsh

    Hs = sp.csr_matrix(H) if not sp.issparse(H) else H
    if np.iscomplexobj(Hs.data):
        Hs = Hs.real
    Hs = Hs.tocsr()
    dim = Hs.shape[0]

    # Spectral bounds (Lanczos, matvec-only) -> scale to [-1, 1].
    emax = float(eigsh(Hs, k=1, which="LA", return_eigenvectors=False)[0])
    emin = float(eigsh(Hs, k=1, which="SA", return_eigenvectors=False)[0])
    c_shift = 0.5 * (emax + emin)
    e_scale = 0.52 * (emax - emin)              # 4% margin so the spectrum fits in [-1, 1]

    # Spectral centroid and width (cheap: trace and Frobenius norm).
    cen = float(Hs.diagonal().sum() / dim) if center is None else float(center)
    m1 = float(Hs.diagonal().sum() / dim)
    m2 = float(Hs.multiply(Hs).sum() / dim)
    sigma = np.sqrt(max(m2 - m1 * m1, 1e-12))

    # Energy window capturing ~oversample*n_levels via the Gaussian bulk DOS.
    half_E = oversample * n_levels * sigma * np.sqrt(2 * np.pi) / (2 * dim)
    a = (cen - half_E - c_shift) / e_scale
    b = (cen + half_E - c_shift) / e_scale
    if degree is None:
        # Jackson-kernel transition width is ~pi/degree; ~4/Delta x is a safe
        # factor (the 0.9 inner-window selection discards the softened edges).
        degree = int(np.clip(4.0 / max((b - a) / 2, 1e-3), 200, 1600))
    jack = _jackson_damping(degree)
    coeffs = _indicator_cheb_coeffs(a, b, degree)

    rng = np.random.default_rng(seed)
    V = rng.standard_normal((dim, int(oversample * n_levels) + 20))

    def Ht(X):
        return (Hs @ X - c_shift * X) / e_scale

    for _ in range(n_iter):
        T0, T1 = V, Ht(V)
        Y = jack[0] * coeffs[0] * T0 + jack[1] * coeffs[1] * T1
        for j in range(2, degree + 1):
            T2 = 2 * Ht(T1) - T0
            Y += jack[j] * coeffs[j] * T2
            T0, T1 = T1, T2
        V, _ = np.linalg.qr(Y)

    M = V.T @ (Hs @ V)                          # Rayleigh-Ritz (original energy)
    theta = np.linalg.eigvalsh(0.5 * (M + M.T))
    return np.sort(theta[np.abs(theta - cen) < 0.9 * half_E])


def level_spacing_ratio_chebyshev(H, n_levels=300, tol=1e-9, **kw):
    """``<r>`` from interior eigenvalues found by the Chebyshev filter.

    .. warning::
       Quantitatively unreliable — see :func:`interior_eigvals_chebyshev`:
       Ritz errors and spurious levels of order the mean spacing bias ``<r>``
       toward the GOE value 0.536 irrespective of the true statistics. Kept
       for backward compatibility; do not use for new results.
    """
    import warnings
    warnings.warn(
        "level_spacing_ratio_chebyshev is biased toward the GOE value by "
        "filter/Ritz errors of order the mean level spacing; use "
        "level_spacing_ratio_interior (shift-invert) instead",
        UserWarning, stacklevel=2)
    return _r_from_levels(interior_eigvals_chebyshev(H, n_levels=n_levels, **kw), tol)
