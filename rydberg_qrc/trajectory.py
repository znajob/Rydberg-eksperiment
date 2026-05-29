"""Scalable state-vector trajectory reservoir.

The trajectory picture needs only a *state vector*, never a density matrix: each
step evolves the state coherently, a projective occupation measurement collapses
it to a classical configuration, and damping is applied as a **classical bit
flip** of the measured bits (decay |r> -> |g> with probability ``damp_prob``).
This reproduces amplitude damping on the post-measurement populations exactly,
so averaging trajectories matches the density-matrix :class:`DampedReservoir`
while scaling to large grids (a 4x4 state vector is 1 MB; its density matrix is
not feasible). Large grids use a sparse Hamiltonian and Krylov state evolution.

A single ``run_trajectory`` is one experimental shot; ``run_mean`` averages over
shots to estimate the readout features ``<n_i>`` and ``<n_i n_j>``.
"""

import numpy as np

from .hamiltonian import RydbergHamiltonian
from .evolution import unitary_eigh, evolve_state
from . import parameters as P

_DENSE_CACHE_DIM = 512   # cache the per-step unitaries up to this Hilbert dim


class TrajectoryReservoir:
    def __init__(self, n=2, m=2, a=1.0, b=1.0, C6=1.0, tau=1.0, omega0=1.0,
                 delta0=0.0, input_scale=1.0, damp_prob=0.0, encode="delta",
                 meas_every=1, sparse=None):
        if encode not in ("delta", "omega"):
            raise ValueError("encode must be 'delta' or 'omega'")
        if meas_every < 1:
            raise ValueError("meas_every must be >= 1")
        self.H = RydbergHamiltonian(n, m, a, b, C6, sparse=sparse)
        self.tau = tau
        self.omega0 = omega0
        self.delta0 = delta0
        self.input_scale = input_scale
        self.damp_prob = damp_prob
        self.encode = encode
        self.meas_every = meas_every
        self.num_sites = self.H.num_sites
        self.dim = self.H.dim
        self._shifts = np.arange(self.num_sites - 1, -1, -1)

    @classmethod
    def from_physical(cls, n=2, m=2, a_um=8.0, b_um=9.0, state="70S",
                      omega_mhz=2.0, delta0_mhz=1.0, input_scale_mhz=3.0,
                      tau_us=0.1, n_atoms=None, damp_prob=0.1, encode="delta",
                      sparse=None):
        omega = P.mhz(omega_mhz)
        if n_atoms is not None:
            omega = P.collective_rabi(omega, n_atoms)
        return cls(n=n, m=m, a=a_um, b=b_um, C6=P.c6_angular(state), tau=tau_us,
                   omega0=omega, delta0=P.mhz(delta0_mhz),
                   input_scale=P.mhz(input_scale_mhz), damp_prob=damp_prob,
                   encode=encode, sparse=sparse)

    def drive_params(self, u):
        if self.encode == "delta":
            return self.omega0, self.delta0 + self.input_scale * u
        return self.omega0 * (1.0 + self.input_scale * u), self.delta0

    def _evolve(self, psi, u, U=None):
        if U is not None:
            return U @ psi
        omega, delta = self.drive_params(u)
        H = self.H.matrix(omega, delta)
        if self.H.sparse:
            return evolve_state(psi, H, self.tau)
        return unitary_eigh(H, self.tau) @ psi

    def _bits(self, c):
        return (int(c) >> self._shifts) & 1

    def _classical_damp(self, bits, rng):
        """Flip excited bits (|r>) to ground with probability ``damp_prob``."""
        if self.damp_prob <= 0.0:
            return bits
        flip = (bits == 1) & (rng.random(self.num_sites) < self.damp_prob)
        return np.where(flip, 0, bits)

    def run_trajectory(self, inputs, rng=None, U_seq=None):
        """One shot. Returns ``(n_meas, num_sites)`` measured occupations, with
        ``n_meas = len(inputs) // meas_every`` — one row per measurement event.

        When ``meas_every > 1`` the state evolves coherently under
        ``U(u_{kM+1}) ... U(u_{(k+1)M})`` between consecutive measurements, so
        single-step features carry memory across ``meas_every`` inputs (the
        every-step limit ``meas_every=1`` is the maximally-dissipative regime
        where ``T = |U|^2`` is doubly stochastic).
        """
        rng = np.random.default_rng() if rng is None else rng
        psi = np.zeros(self.dim, dtype=complex)
        psi[0] = 1.0
        M = self.meas_every
        n_meas = len(inputs) // M
        occ = np.empty((n_meas, self.num_sites))
        for k in range(n_meas):
            for j in range(M):
                idx = k * M + j
                psi = self._evolve(psi, inputs[idx],
                                   U=None if U_seq is None else U_seq[idx])
            prob = np.abs(psi) ** 2
            c = rng.choice(self.dim, p=prob / prob.sum())
            bits = self._classical_damp(self._bits(c), rng)        # classical damping
            occ[k] = bits
            psi[:] = 0.0                                            # collapse / re-prepare
            psi[int(bits @ (1 << self._shifts))] = 1.0
        return occ

    def run_mean(self, inputs, n_shots=200, rng=None, washout=0,
                 include_correlations=True):
        """Average occupations (and pair products) over shots -> feature matrix.

        Returns one row per measurement event, i.e. shape
        ``(len(inputs) // meas_every, n_features)``: bias, ``<n_i>``, and
        (optionally) the upper-triangle ``<n_i n_j>``.
        """
        rng = np.random.default_rng() if rng is None else rng
        U_seq = None
        if (not self.H.sparse) and self.dim <= _DENSE_CACHE_DIM:
            U_seq = [unitary_eigh(self.H.matrix(*self.drive_params(u)), self.tau)
                     for u in inputs]
        n_meas = len(inputs) // self.meas_every
        occ_sum = np.zeros((n_meas, self.num_sites))
        corr_sum = (np.zeros((n_meas, self.num_sites, self.num_sites))
                    if include_correlations else None)
        for _ in range(n_shots):
            o = self.run_trajectory(inputs, rng, U_seq=U_seq)
            occ_sum += o
            if include_correlations:
                corr_sum += o[:, :, None] * o[:, None, :]
        occ = occ_sum / n_shots
        parts = [np.ones((n_meas, 1)), occ]
        if include_correlations:
            iu = np.triu_indices(self.num_sites, 1)
            parts.append((corr_sum / n_shots)[:, iu[0], iu[1]])
        return np.concatenate(parts, axis=1)[washout:]
