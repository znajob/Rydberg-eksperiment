"""Density-matrix quantum channels for the dissipative reservoir.

These implement the strategy of Ricci et al., arXiv:2508.14621 (2025) and
Monzani & Prati, "Enforcing fading memory of noisy quantum echo state
networks": mid-circuit measurement keeps the state from running away, while a
*non-unital* channel -- amplitude damping toward the ground state -- steers the
state away from the maximally mixed state Id/d and thereby enforces a tunable
fading memory. For Rydberg atoms the amplitude-damping channel is native: it is
spontaneous decay |r> -> |g> (jump operator sqrt(gamma) |g><r|).
"""

import numpy as np

from .operators import embed
from .observables import config_occupations


def coherent(rho, U):
    """Unitary step ``rho -> U rho U^dagger``."""
    return U @ rho @ U.conj().T


def amplitude_damping_kraus_2x2(gamma):
    """Single-site amplitude-damping Kraus operators in the {|g>, |r>} basis.

    ``K0 = diag(1, sqrt(1-gamma))`` and ``K1 = sqrt(gamma) |g><r|``; ``gamma`` is
    the per-step decay probability. For a physical decay rate ``Gamma`` over a
    step ``tau`` use ``gamma = 1 - exp(-Gamma*tau)``.
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    return [K0, K1]


def amplitude_damping_kraus(gamma, num_sites):
    """Embedded Kraus pairs ``(K0, K1)`` for per-site amplitude damping.

    Kept for reference/validation; :func:`apply_amplitude_damping` uses the
    cheaper local (tensor-contraction) form instead.
    """
    K0, K1 = amplitude_damping_kraus_2x2(gamma)
    return [(embed(K0, i, num_sites), embed(K1, i, num_sites)) for i in range(num_sites)]


def apply_local_kraus(rho, kraus2, site, num_sites):
    """Apply single-site Kraus operators (``rho -> sum_k K_k rho K_k^dagger``).

    Each ``K_k`` is a ``2x2`` matrix acting on ``site``; the contraction is done
    on the reshaped density tensor in ``O(dim**2)`` rather than ``O(dim**3)``.
    """
    D = rho.shape[0]
    t = np.asarray(rho, dtype=complex).reshape((2,) * num_sites + (2,) * num_sites)
    row, col = site, num_sites + site
    out = np.zeros_like(t)
    for K in kraus2:
        tmp = np.moveaxis(np.tensordot(K, t, axes=([1], [row])), 0, row)
        tmp = np.moveaxis(np.tensordot(K.conj(), tmp, axes=([1], [col])), 0, col)
        out += tmp
    return out.reshape(D, D)


def apply_amplitude_damping(rho, kraus2, num_sites):
    """Apply per-site amplitude damping given single-site Kraus ``kraus2``."""
    for site in range(num_sites):
        rho = apply_local_kraus(rho, kraus2, site, num_sites)
    return rho


def dephasing_mask(num_sites, measured_sites=None):
    """Boolean ``(d, d)`` mask for a projective occupation-basis measurement.

    Measuring the sites in ``measured_sites`` (default: all) and continuing in
    the collapsed state averages, over outcomes, to a dephasing channel that
    keeps only coherences between basis states agreeing on the measured sites.
    Multiplying ``rho`` elementwise by this mask applies that channel. Measuring
    all sites reduces it to keeping the diagonal of ``rho``.
    """
    occ = config_occupations(num_sites)
    if measured_sites is None:
        measured_sites = range(num_sites)
    measured_sites = list(measured_sites)
    for s in measured_sites:
        if not 0 <= s < num_sites:
            raise IndexError(
                f"measured site {s} out of range for {num_sites} sites")
    sub = occ[:, measured_sites]
    if sub.shape[1] == 0:
        return np.ones((len(occ), len(occ)), dtype=bool)
    return (sub[:, None, :] == sub[None, :, :]).all(axis=-1)


def apply_dephasing(rho, mask):
    """Apply the measurement (dephasing) channel ``rho -> rho * mask``."""
    return rho * mask
