"""Driven Rydberg (Ising-type) Hamiltonian on an n x m grid.

In the rotating frame (hbar = 1), with global drive Omega(t) and detuning
Delta(t),

    H(t) = (Omega/2) sum_i sx_i  -  Delta sum_i n_i  +  sum_{i<j} V_ij n_i n_j .

The interaction term is time-independent and built once at construction; the
drive and detuning terms are assembled per call to :meth:`matrix`.

Set ``sparse=True`` (default for >~12 sites) to build the operators with
``scipy.sparse``; the dense matrix is then never formed, so state-vector
evolution (``evolution.evolve_state``) scales to large grids such as 4x4.
"""

import numpy as np
import scipy.sparse as sp

from .geometry import grid_positions, interaction_matrix
from .operators import SX, N, embed


def _embed_sparse(op2, site, num_sites):
    """Embed a single-site 2x2 operator at ``site`` using sparse Kronecker products."""
    op2 = sp.csr_matrix(op2, dtype=complex)
    out = None
    for i in range(num_sites):
        m = op2 if i == site else sp.identity(2, dtype=complex, format="csr")
        out = m if out is None else sp.kron(out, m, format="csr")
    return out


class RydbergHamiltonian:
    def __init__(self, n, m, a, b, C6, sparse=None):
        self.n = n
        self.m = m
        self.a = a
        self.b = b
        self.C6 = C6
        self.num_sites = n * m
        self.dim = 2 ** self.num_sites
        if sparse is None:
            sparse = self.num_sites > 12      # dense is fine up to ~12 sites
        self.sparse = sparse

        self.positions = grid_positions(n, m, a, b)
        self.V = interaction_matrix(self.positions, C6)

        embed_fn = _embed_sparse if sparse else embed
        self.sx = [embed_fn(SX, i, self.num_sites) for i in range(self.num_sites)]
        self.n_op = [embed_fn(N, i, self.num_sites) for i in range(self.num_sites)]

        # Time-independent pieces, precomputed.
        self._sum_sx = sum(self.sx)
        self._sum_n = sum(self.n_op)
        if sparse:
            self._H_int = sp.csr_matrix((self.dim, self.dim), dtype=complex)
        else:
            self._H_int = np.zeros((self.dim, self.dim), dtype=complex)
        for i in range(self.num_sites):
            for j in range(i + 1, self.num_sites):
                self._H_int = self._H_int + self.V[i, j] * (self.n_op[i] @ self.n_op[j])

    def matrix(self, omega, delta, delta_local=None):
        """Hamiltonian for scalar ``omega`` and ``delta`` (sparse if built sparse).

        ``delta_local`` (length-``num_sites`` array, optional) adds a
        site-dependent detuning offset ``- sum_j delta_local[j] n_j`` on top of
        the uniform ``delta`` -- the local-pulse term ``alpha_j Delta_l`` of
        Kornjaca et al. (arXiv:2407.02553), Eq. (1).
        """
        H = 0.5 * omega * self._sum_sx - delta * self._sum_n + self._H_int
        if delta_local is None:
            return H
        delta_local = np.asarray(delta_local)
        if len(delta_local) != self.num_sites:
            raise ValueError(
                f"delta_local must have {self.num_sites} entries, got {len(delta_local)}"
            )
        for j, dj in enumerate(delta_local):
            if dj != 0.0:
                H = H - dj * self.n_op[j]
        return H

    @property
    def interaction_term(self):
        """The constant interaction Hamiltonian ``sum_{i<j} V_ij n_i n_j``."""
        return self._H_int
