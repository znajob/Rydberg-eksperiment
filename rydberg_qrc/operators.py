"""Single-site operators and their embedding into the many-body Hilbert space.

Convention: each site is a two-level system with basis {|g>, |r>}, where
|g> = (1, 0) is the ground state and |r> = (0, 1) the Rydberg state.
The many-body basis orders site 0 as the most significant (leftmost) factor
in the Kronecker product, i.e. |s_0 s_1 ... s_{N-1}>.
"""

import numpy as np

# Single-site (2x2) operators in the {|g>, |r>} basis.
I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
N = np.array([[0, 0], [0, 1]], dtype=complex)  # Rydberg number n = |r><r|


def embed(op, site, num_sites, with_for=False):
    """Embed a single-site operator ``op`` acting on ``site`` into the
    full ``2**num_sites``-dimensional Hilbert space (identity elsewhere)."""
    if not 0 <= site < num_sites:
        raise IndexError(f"site {site} out of range for {num_sites} sites")
    if with_for:
        mats = [I2] * num_sites
        mats[site] = np.asarray(op, dtype=complex)
        out = mats[0]
        for mat in mats[1:]:
            out = np.kron(out, mat)
    else:
        out = np.kron(np.kron(np.eye(2**site), np.asarray(op)),
                      np.eye(2**(num_sites-site-1)))
    return out


def ground_state(num_sites):
    """Return |gg...g> as a state vector of length ``2**num_sites``."""
    psi = np.zeros(2 ** num_sites, dtype=complex)
    psi[0] = 1.0  # |g> = index 0 on every site -> global index 0
    return psi
