"""Driven Rydberg (Ising-type) Hamiltonian on an n x m grid.

In the rotating frame (hbar = 1), with global drive Omega(t) and detuning
Delta(t),

    H(t) = (Omega/2) sum_i sx_i  -  Delta sum_i n_i  +  sum_{i<j} V_ij n_i n_j .

The interaction term is time-independent and built once at construction; the
drive and detuning terms are assembled per call to :meth:`matrix`.
"""

import numpy as np

from .geometry import grid_positions, interaction_matrix
from .operators import SX, N, embed


class RydbergHamiltonian:
    def __init__(self, n, m, a, b, C6):
        self.n = n
        self.m = m
        self.a = a
        self.b = b
        self.C6 = C6
        self.num_sites = n * m
        self.dim = 2 ** self.num_sites

        self.positions = grid_positions(n, m, a, b)
        self.V = interaction_matrix(self.positions, C6)

        # Embedded single-site operators (reused for Hamiltonian + readout).
        self.sx = [embed(SX, i, self.num_sites) for i in range(self.num_sites)]
        self.n_op = [embed(N, i, self.num_sites) for i in range(self.num_sites)]

        # Time-independent pieces, precomputed.
        self._sum_sx = sum(self.sx)
        self._sum_n = sum(self.n_op)
        self._H_int = np.zeros((self.dim, self.dim), dtype=complex)
        for i in range(self.num_sites):
            for j in range(i + 1, self.num_sites):
                self._H_int += self.V[i, j] * (self.n_op[i] @ self.n_op[j])

    def matrix(self, omega, delta):
        """Return the dense Hamiltonian for scalar ``omega`` and ``delta``."""
        return 0.5 * omega * self._sum_sx - delta * self._sum_n + self._H_int

    @property
    def interaction_term(self):
        """The constant interaction Hamiltonian ``sum_{i<j} V_ij n_i n_j``."""
        return self._H_int
