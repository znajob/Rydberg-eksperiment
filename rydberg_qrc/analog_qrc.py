"""Analog QRC model of Kornjaca et al., arXiv:2407.02553 (QuEra Aquila, 2024).

This is a *feature-map* reservoir, not a stream-processing one. For each
datapoint, an entire input feature vector ``x`` is encoded into the Rydberg
Hamiltonian (by one of three schemes), the state is evolved from the ground
state for a single quench, and local one- and two-point Pauli-Z observables
are read out at ``V`` probe times to build the embedding. The reservoir is
RESET between datapoints; temporal information enters through the feature
vector itself (a sliding window of past samples for time series).

Hamiltonian (paper Eq. 1):

    H(t) = (Omega(t)/2) sum_j (|g_j><r_j| + h.c.)
         + sum_{j<k} V_jk n_j n_k
         - sum_j (Delta_g(t) + alpha_j Delta_l(t)) n_j

Three encodings:

* ``global_pulse`` -- Delta_g(t_i) = Delta_g^max * x_i  (one input per
  sub-interval, the input *is* the pulse waveform).
* ``position``    -- V_il = V^(0)(1 + lambda * x_i) on row nearest-neighbour
  bonds (input modulates the interaction graph).
* ``local_pulse`` -- alpha_j Delta_l = Delta_l^max * x_j  (one input per
  atom, becomes a static site-dependent detuning during the quench).

The paper identifies a universal regime where the mixing scale ``Omega``,
the entangling scale ``V``, and the encoding scale are of comparable
magnitude (~MHz), inside which no hyperparameter optimisation is needed.
"""

import numpy as np

from . import parameters as P
from .evolution import propagate_constant
from .hamiltonian import RydbergHamiltonian
from .observables import config_occupations


class AnalogQRCReservoir:
    """Kornjaca-style analog QRC on an ``n x m`` Rydberg grid.

    Parameters
    ----------
    n, m, a, b, C6 : int, int, float, float, float
        Geometry and van der Waals coefficient.
    omega : float
        Global Rabi frequency Omega (constant during the quench).
    delta0 : float, default 0.0
        Baseline global detuning ``Delta_g``.
    encoding : {'global_pulse', 'position', 'local_pulse'}
    input_scale : float
        Maps a feature value in roughly ``[0, 1]`` to a detuning swing
        (pulse encodings) or to the position-modulation coefficient ``lambda``
        (position encoding).
    step_tau : float
        Duration of one sub-interval. For ``global_pulse`` each input value is
        held for ``step_tau`` (total quench = ``len(x) * step_tau``); for the
        other encodings the total quench is ``n_probes * step_tau``.
    n_probes : int, default 4
        Number of probe (measurement) times within the quench. For
        ``global_pulse`` you may pass ``None`` to probe at every sub-interval;
        probes are placed at the LAST ``n_probes`` sub-intervals (late probes
        carry the input information; each probe time is a separate destructive
        sequence set experimentally). If ``n_probes > len(x)`` the effective
        probe count is ``len(x)``, so the embedding then has
        ``len(x) * features_per_probe`` entries — compute expected dimensions
        with ``min(n_probes, window) * features_per_probe``.
    include_correlations : bool, default True
        Include pairwise ``<Z_j Z_k>`` in the embedding (in addition to ``<Z_j>``).
    """

    def __init__(self, n=2, m=2, a=1.0, b=1.0, C6=1.0, omega=1.0, delta0=0.0,
                 encoding="local_pulse", input_scale=1.0, step_tau=1.0,
                 n_probes=4, include_correlations=True, n_shots=None, seed=None):
        if encoding not in ("global_pulse", "position", "local_pulse"):
            raise ValueError("encoding must be one of "
                             "'global_pulse', 'position', 'local_pulse'")
        self.n, self.m = n, m
        self.a, self.b = a, b
        self.C6 = C6
        self.omega = omega
        self.delta0 = delta0
        self.encoding = encoding
        self.input_scale = input_scale
        self.step_tau = step_tau
        self.n_probes = n_probes
        self.include_correlations = include_correlations
        # Shot-noise simulation: when ``n_shots`` is set, each probe draws
        # ``n_shots`` projective measurements in the computational basis from
        # the current ``|psi|^2`` and reports the sample-mean estimates of
        # ``<Z_j>`` / ``<Z_j Z_k>`` (statistical error ~ ``1/sqrt(n_shots)``).
        self.n_shots = n_shots
        self._rng = np.random.default_rng(seed)

        # Base Hamiltonian; for ``position`` we rebuild the interaction term
        # per datapoint (but reuse the cached single-site operators below).
        self.H = RydbergHamiltonian(n, m, a, b, C6)
        self.num_sites = self.H.num_sites
        self._occ = config_occupations(self.num_sites)
        if include_correlations:
            self._pair_idx = np.triu_indices(self.num_sites, 1)

        # For position encoding, list the row NN bonds and cache the per-bond
        # interaction operators n_i n_j so we can rebuild H_int cheaply.
        if encoding == "position":
            self._row_bonds = [(r * m + c, r * m + c + 1)
                               for r in range(n) for c in range(m - 1)]
            all_bonds = [(i, j) for i in range(self.num_sites)
                         for j in range(i + 1, self.num_sites)]
            self._bond_ops = {(i, j): self.H.n_op[i] @ self.H.n_op[j]
                              for (i, j) in all_bonds}

    # ------------------------------------------------------------------
    # Constructors / introspection

    @classmethod
    def from_physical(cls, n=2, m=2, a_um=8.0, b_um=8.0, state="70S",
                      omega_mhz=1.5, delta0_mhz=0.0, input_scale_mhz=1.5,
                      tau_us=0.2, encoding="local_pulse", n_probes=4,
                      n_atoms=None, include_correlations=True):
        """Build in physical units (um, MHz, us).

        Defaults sit in the universal regime of the paper: at 8 um spacing
        for the Cs 70S coefficient one has ``V/2pi ~ 2.5 MHz`` (the often-quoted
        3.3 MHz is the Rb 70S / Bernien value); choosing ``Omega/2pi`` and
        ``Delta^max/2pi`` of ~1.5 MHz puts mixing, entangling, and encoding
        scales all comparable.

        For ``encoding='position'`` the input scale is the *dimensionless*
        modulation coefficient ``lambda`` in ``V0*(1 + lambda*x)`` and is
        passed through unconverted (``input_scale_mhz`` is then a misnomer
        kept for signature stability); only the pulse encodings convert
        MHz -> rad/us.
        """
        omega = P.mhz(omega_mhz)
        if n_atoms is not None:
            omega = P.collective_rabi(omega, n_atoms)
        input_scale = (input_scale_mhz if encoding == "position"
                       else P.mhz(input_scale_mhz))
        return cls(n=n, m=m, a=a_um, b=b_um, C6=P.c6_angular(state),
                   omega=omega, delta0=P.mhz(delta0_mhz),
                   encoding=encoding, input_scale=input_scale,
                   step_tau=tau_us, n_probes=n_probes,
                   include_correlations=include_correlations)

    @property
    def position_feature_dim(self):
        """Number of input features expected by ``position`` encoding."""
        return self.n * (self.m - 1)

    @property
    def features_per_probe(self):
        d = self.num_sites
        if self.include_correlations:
            d += self.num_sites * (self.num_sites - 1) // 2
        return d

    # ------------------------------------------------------------------
    # State / observables

    def _ground(self):
        psi = np.zeros(self.H.dim, dtype=complex)
        psi[0] = 1.0
        return psi

    def reset_rng(self, seed=None):
        """Reset the internal shot-sampling RNG (useful for reproducible runs)."""
        self._rng = np.random.default_rng(seed)

    def _probe(self, psi):
        """Return ``<Z_j>`` and (optionally) ``<Z_j Z_k>`` for the current state.

        If ``self.n_shots is None``: exact expectation values from ``|psi|^2``.
        Else: sample-mean estimates from ``n_shots`` projective measurements
        in the computational basis (paper convention ``Z_j = 2 n_j - I_j``).
        """
        p = np.abs(psi) ** 2
        if self.n_shots is None:
            nj = self._occ.T @ p
            Zj = 2.0 * nj - 1.0
            if not self.include_correlations:
                return Zj
            njk = np.einsum("ci,cj,c->ij", self._occ, self._occ, p)
            j, k = self._pair_idx
            ZjZk = 4.0 * njk[j, k] - 2.0 * (nj[j] + nj[k]) + 1.0
            return np.concatenate([Zj, ZjZk])
        # Shot-noise sampling: draw n_shots configurations, average single-shot
        # values z_j = 2 n_j - 1 and z_j z_k (a single measurement gives both).
        p = p / p.sum()
        samples = self._rng.choice(self.H.dim, size=self.n_shots, p=p)
        z = 2.0 * self._occ[samples] - 1.0          # (n_shots, num_sites) in {-1, +1}
        Zj = z.mean(axis=0)
        if not self.include_correlations:
            return Zj
        j, k = self._pair_idx
        ZjZk = (z[:, j] * z[:, k]).mean(axis=0)
        return np.concatenate([Zj, ZjZk])

    def _evolve_static(self, H, n_steps):
        """Evolve from |g..g> under a static H, probing at each step's end."""
        psi = self._ground()
        feats = []
        for _ in range(n_steps):
            psi = propagate_constant(psi, H, self.step_tau)
            feats.append(self._probe(psi))
        return np.concatenate(feats)

    # ------------------------------------------------------------------
    # Encodings

    def _embed_global_pulse(self, x):
        x = np.asarray(x, dtype=float)
        d = len(x)
        if self.n_probes is None or self.n_probes >= d:
            probe_at = set(range(d))
        else:
            # Probe the LAST n_probes sub-intervals. A probe after sub-interval
            # i is independent of every later input, so early probes are wasted
            # sequences: the old linspace placement with n_probes=1 probed after
            # the FIRST sub-interval, making the embedding blind to all but
            # x[0] (exact MC 1.07 vs 2.75 for a final-step probe at equal cost).
            probe_at = set(range(d - self.n_probes, d))
        psi = self._ground()
        feats = []
        for i, xi in enumerate(x):
            H_i = self.H.matrix(self.omega, self.delta0 + self.input_scale * xi)
            psi = propagate_constant(psi, H_i, self.step_tau)
            if i in probe_at:
                feats.append(self._probe(psi))
        return np.concatenate(feats)

    def _embed_local_pulse(self, x):
        x = np.asarray(x, dtype=float)
        if len(x) != self.num_sites:
            raise ValueError(f"local_pulse encoding expects {self.num_sites} "
                             f"features, got {len(x)}")
        H = self.H.matrix(self.omega, self.delta0,
                          delta_local=self.input_scale * x)
        return self._evolve_static(H, self.n_probes)

    def _embed_position(self, x):
        x = np.asarray(x, dtype=float)
        if len(x) != self.position_feature_dim:
            raise ValueError(f"position encoding expects "
                             f"{self.position_feature_dim} features, got {len(x)}")
        # Row NN bonds carry the input modulation; other bonds unchanged.
        # NOTE (realizability): modulating ONLY the row bonds while holding
        # column/diagonal bonds fixed corresponds to displacing atoms along
        # well-separated parallel 1D chains (the paper's geometry). On a square
        # 2x2 grid the fixed column bonds are as strong as the modulated row
        # bonds, so this encoding is not realizable there by moving atoms —
        # use b >> a (well-separated rows) for a physical interpretation.
        factors = dict.fromkeys(self._bond_ops, 1.0)
        for bond, xv in zip(self._row_bonds, x):
            f = 1.0 + self.input_scale * xv
            if f <= 0.0:
                raise ValueError(
                    f"position encoding: 1 + lambda*x must stay positive "
                    f"(got {f:.3g} for bond {bond}; lambda={self.input_scale}, "
                    f"x={xv}) — V would vanish or turn attractive")
            factors[bond] = f
        H_int = 0 * self.H._H_int                  # zero of the right type / dim
        for bond, op in self._bond_ops.items():
            H_int = H_int + factors[bond] * self.H.V[bond[0], bond[1]] * op
        H = (0.5 * self.omega * self.H._sum_sx
             - self.delta0 * self.H._sum_n + H_int)
        return self._evolve_static(H, self.n_probes)

    # ------------------------------------------------------------------
    # Public API

    def embed(self, x):
        """Embed one feature vector into a Pauli-Z correlator feature vector."""
        if self.encoding == "global_pulse":
            return self._embed_global_pulse(x)
        if self.encoding == "local_pulse":
            return self._embed_local_pulse(x)
        return self._embed_position(x)

    def embed_batch(self, X):
        """Embed a ``(n_samples, n_features)`` array -> ``(n_samples, dim)``."""
        return np.array([self.embed(x) for x in X])


def sliding_windows(series, window):
    """Build a ``(T - window, window)`` sliding-window matrix from a 1D series.

    Used to turn a time series into datapoint feature vectors for one-step
    prediction (paper Sec. "Timeseries prediction"): each row is a window of
    ``window`` consecutive samples; the natural target ``y[t]`` is
    ``series[t + window]``.
    """
    series = np.asarray(series, dtype=float)
    if len(series) < window + 1:
        raise ValueError("series too short for the requested window")
    return np.stack([series[t:t + window] for t in range(len(series) - window)])
