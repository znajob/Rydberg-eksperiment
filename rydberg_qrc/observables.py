"""Readout observables and reservoir feature construction.

For a state vector ``psi`` and a :class:`~rydberg_qrc.hamiltonian.RydbergHamiltonian`
``H`` (which carries the embedded site operators), these helpers return the
expectation values used as reservoir features: per-site Rydberg populations
and density-density correlations.
"""

import numpy as np


def config_occupations(num_sites):
    """Occupation pattern of every computational-basis configuration.

    Returns a ``(2**num_sites, num_sites)`` array of 0/1, where row ``c`` gives
    the Rydberg occupation of each site for basis state ``|c>`` (site 0 is the
    most significant bit, matching the Kronecker ordering in ``operators``).
    The computational basis *is* the occupation basis, so measuring all
    occupations is a measurement in this basis with probabilities ``|psi|**2``.
    """
    c = np.arange(2 ** num_sites)
    shifts = np.arange(num_sites - 1, -1, -1)
    return ((c[:, None] >> shifts[None, :]) & 1).astype(float)


def expectation(psi, op):
    """Real part of <psi|op|psi> (op is assumed Hermitian)."""
    return float(np.real(np.vdot(psi, op @ psi)))


def rydberg_populations(psi, H):
    """Per-site Rydberg populations ``<n_i>`` as a length-``num_sites`` array."""
    return np.array([expectation(psi, op) for op in H.n_op])


def density_density(psi, H):
    """Full ``<n_i n_j>`` matrix (symmetric, diagonal = ``<n_i>``)."""
    ns = H.n_op
    k = H.num_sites
    M = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            val = expectation(psi, ns[i] @ ns[j])
            M[i, j] = M[j, i] = val
    return M


def connected_correlations(psi, H):
    """Connected correlations ``<n_i n_j> - <n_i><n_j>`` (off-diagonal part)."""
    pops = rydberg_populations(psi, H)
    M = density_density(psi, H)
    return M - np.outer(pops, pops)


def feature_vector(psi, H, include_correlations=True, bias=True):
    """Assemble a reservoir feature vector from a state.

    Layout: optional constant bias term, then per-site populations ``<n_i>``,
    then (if requested) the upper-triangle off-diagonal ``<n_i n_j>`` (i<j).
    """
    pops = rydberg_populations(psi, H)
    parts = []
    if bias:
        parts.append(np.array([1.0]))
    parts.append(pops)
    if include_correlations:
        M = density_density(psi, H)
        iu = np.triu_indices(H.num_sites, k=1)
        parts.append(M[iu])
    return np.concatenate(parts)
