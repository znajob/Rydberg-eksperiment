"""Weak-measurement (partial-retrieval) trajectory reservoir.

This is the **hardware-native** trajectory scheme for the cloud-superatom
platform, and the realizable surrogate for the coherent 'rotate' reset of
:class:`~rydberg_qrc.trajectory.TrajectoryReservoir` (Ricci et al.,
arXiv:2508.14621, Eq. 6): the physical effect 'rotate' was designed to capture
-- coherence surviving the dissipation event -- is delivered by *partial
retrieval* with no re-preparation, no site addressing, and no feedforward.

Physical picture (Dudin et al., Nature Physics 8, 790 (2012); retrieval theory
Gorshkov et al., PRA 76, 033805 (2007); partial retrieval Wang et al.,
arXiv:1909.09766): after the coherent drive of each step, a *weak retrieval
pulse* (read-pulse area < pi) converts a stored Rydberg excitation to a photon
with tunable probability ``eta``. Per site this is the two-outcome Kraus pair

    K0 = diag(1, sqrt(1 - eta))     (no click: partial no-jump backaction)
    K1 = sqrt(eta) |g><r|           (click: excitation removed, photon out)

A click collapses ``|r> -> |g>`` on that site and records 1; no-click applies
``K0`` and renormalises, recording 0. Pure states stay pure, so a state vector
suffices, and the *ensemble average* of the unraveling is exactly the per-site
amplitude-damping channel with ``gamma = eta`` -- the measurement strength
doubles as the fading-memory knob. The run simply continues after every weak
pulse: one prepared sequence yields a click record at every event.

Feature layout matches ``TrajectoryReservoir.run_mean``: bias, ``<click_i>``,
and the upper-triangle pair products ``<click_i click_j>`` from the SAME click
strings, with

    E[click_i]         = eta   * <n_i>       (pre-pulse state)
    E[click_i click_j] = eta^2 * <n_i n_j>   (i != j, exactly)

**Caveat (detection efficiency).** The records here assume every retrieved
photon is detected. Real click records are thinned by the collection/detection
efficiency (~0.06 in Dudin 2012, ~0.1-0.4 with modern collection); feature SNR
at a fixed number of prepared runs scales accordingly, and benchmarks must
model it. **Caveat (classical null).** Any benchmark of this scheme must be
compared against :mod:`rydberg_qrc.baselines` -- see that module's docstring.
"""

import numpy as np

from .hamiltonian import RydbergHamiltonian
from .evolution import unitary_eigh
from .observables import config_occupations
from . import parameters as P


class WeakMeasurementReservoir:
    """Trajectory reservoir read out by weak (partial-retrieval) measurement.

    Parameters mirror :class:`~rydberg_qrc.trajectory.TrajectoryReservoir`;
    ``eta`` (retrieval probability per excitation per event, 0..1) replaces
    ``damp_prob``/``damp_mode`` and is simultaneously the measurement strength
    and the amplitude-damping (fading-memory) rate. ``meas_every=M`` applies
    one weak pulse per ``M`` coherently-driven inputs.
    """

    def __init__(self, n=2, m=2, a=1.0, b=1.0, C6=1.0, tau=1.0, omega0=1.0,
                 delta0=0.0, input_scale=1.0, eta=0.2, encode="delta",
                 meas_every=1, delta_local=None):
        if encode not in ("delta", "omega"):
            raise ValueError("encode must be 'delta' or 'omega'")
        if meas_every < 1:
            raise ValueError("meas_every must be >= 1")
        if not 0.0 <= eta <= 1.0:
            raise ValueError("eta must be in [0, 1]")
        self.H = RydbergHamiltonian(n, m, a, b, C6, sparse=False)
        self.tau = tau
        self.omega0 = omega0
        self.delta0 = delta0
        self.input_scale = input_scale
        self.eta = eta
        self.encode = encode
        self.meas_every = meas_every
        self.delta_local = (None if delta_local is None
                            else np.asarray(delta_local, dtype=float))
        self.num_sites = self.H.num_sites
        self.dim = self.H.dim
        shifts = np.arange(self.num_sites - 1, -1, -1)
        idx = np.arange(self.dim)
        # Per site: boolean mask of basis states with that site excited, and
        # the index map that removes the excitation (bit -> 0).
        self._excited = [(idx >> shifts[i]) & 1 == 1 for i in range(self.num_sites)]
        self._lowered = [idx & ~(1 << shifts[i]) for i in range(self.num_sites)]

    @classmethod
    def from_physical(cls, n=2, m=2, a_um=8.0, b_um=9.0, state="70S",
                      omega_mhz=2.0, delta0_mhz=1.0, input_scale_mhz=3.0,
                      tau_us=0.1, n_atoms=None, eta=0.2, encode="delta",
                      meas_every=1, delta_local_mhz=None):
        omega = P.mhz(omega_mhz)
        if n_atoms is not None:
            omega = P.collective_rabi(omega, n_atoms)
        return cls(n=n, m=m, a=a_um, b=b_um, C6=P.c6_angular(state), tau=tau_us,
                   omega0=omega, delta0=P.mhz(delta0_mhz),
                   input_scale=P.mhz(input_scale_mhz), eta=eta, encode=encode,
                   meas_every=meas_every,
                   delta_local=None if delta_local_mhz is None else P.mhz(delta_local_mhz))

    def drive_params(self, u):
        # Additive in both channels; input_scale is an angular rate (rad/us).
        if self.encode == "delta":
            return self.omega0, self.delta0 + self.input_scale * u
        return self.omega0 + self.input_scale * u, self.delta0

    def _unitaries(self, inputs):
        return [unitary_eigh(
            self.H.matrix(*self.drive_params(u), delta_local=self.delta_local),
            self.tau) for u in inputs]

    def _weak_measure_site(self, psi, site, rng):
        """Apply the {K0, K1} pair on one site; return (psi, click)."""
        exc = self._excited[site]
        p1 = float(np.sum(np.abs(psi[exc]) ** 2))
        if rng.random() < self.eta * p1:
            # Click: K1 = sqrt(eta)|g><r| -- move excited amplitudes down.
            out = np.zeros_like(psi)
            low = self._lowered[site][exc]
            out[low] = psi[exc]
            return out / np.linalg.norm(out), 1
        # No click: K0 = diag(1, sqrt(1-eta)) on this site.
        psi = psi.copy()
        psi[exc] *= np.sqrt(1.0 - self.eta)
        return psi / np.linalg.norm(psi), 0

    def run_trajectory(self, inputs, rng=None, U_seq=None):
        """One shot: ``(len(inputs) // meas_every, num_sites)`` click records.

        Inputs beyond ``n_meas * meas_every`` are silently dropped, matching
        :meth:`TrajectoryReservoir.run_trajectory`.
        """
        rng = np.random.default_rng() if rng is None else rng
        if U_seq is None:
            U_seq = self._unitaries(inputs)
        psi = np.zeros(self.dim, dtype=complex)
        psi[0] = 1.0
        M = self.meas_every
        n_meas = len(inputs) // M
        clicks = np.empty((n_meas, self.num_sites))
        for k in range(n_meas):
            for j in range(M):
                psi = U_seq[k * M + j] @ psi
            for site in range(self.num_sites):
                psi, c = self._weak_measure_site(psi, site, rng)
                clicks[k, site] = c
        return clicks

    def run_mean(self, inputs, n_shots=200, rng=None, washout=0,
                 include_correlations=True):
        """Average click records over shots -> feature matrix.

        Same layout as ``TrajectoryReservoir.run_mean``: bias, ``<click_i>``,
        and (optionally) the upper-triangle ``<click_i click_j>`` from the same
        strings. One prepared run supplies clicks at *every* event, so the
        experimental cost of the whole matrix is ``n_shots`` sequences.
        """
        rng = np.random.default_rng() if rng is None else rng
        U_seq = self._unitaries(inputs)
        n_meas = len(inputs) // self.meas_every
        s = np.zeros((n_meas, self.num_sites))
        ss = (np.zeros((n_meas, self.num_sites, self.num_sites))
              if include_correlations else None)
        for _ in range(n_shots):
            c = self.run_trajectory(inputs, rng, U_seq=U_seq)
            s += c
            if include_correlations:
                ss += c[:, :, None] * c[:, None, :]
        mean = s / n_shots
        parts = [np.ones((n_meas, 1)), mean]
        if include_correlations:
            iu = np.triu_indices(self.num_sites, 1)
            parts.append((ss / n_shots)[:, iu[0], iu[1]])
        return np.concatenate(parts, axis=1)[washout:]

    def ensemble_reference(self, inputs, include_correlations=True, washout=0):
        """Exact (infinite-shot) feature matrix via density-matrix evolution.

        Evolves ``rho`` with the step unitaries and the per-site amplitude
        -damping channel (``gamma = eta``), and reads the click means from the
        pre-pulse state: ``[1, eta*<n_i>, eta^2*<n_i n_j>]``. This is the CPTP
        average of the click unraveling and the validation target for
        :meth:`run_mean`.
        """
        from . import channels as ch
        occ = config_occupations(self.num_sites)
        kraus2 = ch.amplitude_damping_kraus_2x2(self.eta)
        U_seq = self._unitaries(inputs)
        n_meas = len(inputs) // self.meas_every
        rho = np.zeros((self.dim, self.dim), dtype=complex)
        rho[0, 0] = 1.0
        rows = []
        iu = np.triu_indices(self.num_sites, 1)
        for k in range(n_meas):
            for j in range(self.meas_every):
                rho = ch.coherent(rho, U_seq[k * self.meas_every + j])
            diag = np.real(np.diag(rho))
            n = occ.T @ diag
            parts = [np.array([1.0]), self.eta * n]
            if include_correlations:
                nn = np.einsum("ci,cj,c->ij", occ, occ, diag)
                parts.append(self.eta ** 2 * nn[iu])
            rows.append(np.concatenate(parts))
            rho = ch.apply_amplitude_damping(rho, kraus2, self.num_sites)
        return np.array(rows)[washout:]
