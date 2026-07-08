"""Dissipative (density-matrix) Rydberg reservoir with controllable damping.

Implements the strategy of Ricci et al. (arXiv:2508.14621) and Monzani & Prati:
each step encodes the input in the drive, evolves coherently, applies a tunable
amplitude-damping channel (native Rydberg decay |r> -> |g>), and performs a
projective occupation-basis measurement (continuing in the collapsed state,
i.e. dephasing on the ensemble). The damping rate ``gamma`` enforces fading
memory: at ``gamma = 0`` the repeated measurement drives the state to the
maximally mixed state and the readout is blind; an intermediate ``gamma`` keeps
the state input-sensitive with a finite memory; large ``gamma`` forgets too
fast. The readout uses ``<n_i>`` and density-density correlations ``<n_i n_j>``.
"""

import numpy as np

from .hamiltonian import RydbergHamiltonian
from .observables import config_occupations
from .evolution import unitary_eigh
from . import channels as ch
from . import parameters as P


class DampedReservoir:
    def __init__(self, n=2, m=2, a=1.0, b=1.0, C6=1.0, tau=1.0,
                 omega0=1.0, delta0=0.0, input_scale=1.0, gamma=0.1,
                 encode="delta", measured_sites=None, include_correlations=True,
                 delta_local=None):
        if encode not in ("delta", "omega"):
            raise ValueError("encode must be 'delta' or 'omega'")
        self.H = RydbergHamiltonian(n, m, a, b, C6)
        self.tau = tau
        self.omega0 = omega0
        self.delta0 = delta0
        self.input_scale = input_scale
        self.encode = encode
        self.include_correlations = include_correlations
        self.delta_local = (None if delta_local is None
                            else np.asarray(delta_local, dtype=float))
        self._occ = config_occupations(self.H.num_sites)          # (dim, num_sites)
        self._mask = ch.dephasing_mask(self.H.num_sites, measured_sites)
        self.set_gamma(gamma)

    @property
    def num_sites(self):
        return self.H.num_sites

    def set_gamma(self, gamma):
        """Set the per-step damping probability (recomputes Kraus operators)."""
        self.gamma = gamma
        self._kraus2 = ch.amplitude_damping_kraus_2x2(gamma)

    @classmethod
    def from_physical(cls, n=2, m=2, a_um=8.0, b_um=9.0, state="70S",
                      omega_mhz=2.0, delta0_mhz=1.0, input_scale_mhz=3.0,
                      tau_us=0.1, n_atoms=None, gamma=0.1, encode="delta",
                      measured_sites=None, include_correlations=True,
                      delta_local_mhz=None):
        """Build from physical units (um, MHz, us); see RydbergReservoir.from_physical."""
        omega = P.mhz(omega_mhz)
        if n_atoms is not None:
            omega = P.collective_rabi(omega, n_atoms)
        return cls(n=n, m=m, a=a_um, b=b_um, C6=P.c6_angular(state), tau=tau_us,
                   omega0=omega, delta0=P.mhz(delta0_mhz),
                   input_scale=P.mhz(input_scale_mhz), gamma=gamma, encode=encode,
                   measured_sites=measured_sites, include_correlations=include_correlations,
                   delta_local=None if delta_local_mhz is None else P.mhz(delta_local_mhz))

    def drive_params(self, u):
        # Additive in both channels; input_scale is an angular rate (rad/us).
        # (The omega branch used to be multiplicative, silently treating the
        # rad/us input_scale from from_physical as dimensionless — ~2*pi
        # overdrive.)
        if self.encode == "delta":
            return self.omega0, self.delta0 + self.input_scale * u
        return self.omega0 + self.input_scale * u, self.delta0

    def step(self, rho, u):
        """One reservoir step: encode + evolve, damp, measure."""
        omega, delta = self.drive_params(u)
        U = unitary_eigh(self.H.matrix(omega, delta, delta_local=self.delta_local),
                         self.tau)
        rho = ch.coherent(rho, U)
        rho = ch.apply_amplitude_damping(rho, self._kraus2, self.num_sites)
        rho = ch.apply_dephasing(rho, self._mask)
        return rho

    def features(self, rho):
        """Readout features from a state: bias, ``<n_i>``, and ``<n_i n_j>``."""
        diag = np.real(np.diag(rho))
        n = self._occ.T @ diag                       # <n_i> (n_i is diagonal)
        parts = [np.array([1.0]), n]
        if self.include_correlations:
            nn = np.einsum("ci,cj,c->ij", self._occ, self._occ, diag)
            parts.append(nn[np.triu_indices(self.num_sites, 1)])
        return np.concatenate(parts)

    def ground_state(self):
        rho = np.zeros((self.H.dim, self.H.dim), dtype=complex)
        rho[0, 0] = 1.0
        return rho

    def run(self, inputs, rho0=None, washout=0):
        """Drive the reservoir and collect the feature design matrix."""
        rho = self.ground_state() if rho0 is None else np.array(rho0, dtype=complex)
        feats = []
        for u in inputs:
            rho = self.step(rho, u)
            feats.append(self.features(rho))
        return np.array(feats)[washout:]
