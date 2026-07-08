"""Measurement-feedback ("trajectory picture") reservoir.

Each step: evolve the current state under ``U = exp(-i H(Omega,Delta) tau)``,
projectively measure *all* Rydberg occupations (a measurement in the
computational/occupation basis, outcome probabilities ``|psi|**2``), record the
outcome configuration, and use it to choose the next step's drive. A single
experimental run is one stochastic **trajectory**; averaging over runs gives the
ensemble (a discrete-time dephasing master equation).

``restart`` sets the post-measurement state:
  * ``'collapse'`` -- re-prepare the measured configuration (the genuine
    trajectory picture; needs site-selective preparation or QND readout).
  * ``'ground'``   -- re-prepare ``|g...g>`` (feedback enters only through the
    chosen drive parameters).

Input enters the global drive; ``feedback_gain`` adds a term proportional to a
scalar function of the measured occupations (only global ``Omega``/``Delta`` are
controllable, so the feedback channel is scalar).

Important regime note (see the project note / README): measuring at *every*
elementary step is the maximally dissipative limit. The transition matrix
``T = |U|**2`` is then doubly stochastic, the configuration distribution relaxes
to uniform, and single-time means ``<n_i>`` carry essentially no memory --
delayed information hides in high-order multi-time correlations. Useful memory
needs either infrequent/partial measurement (coherence between collapses) or the
windowed protocol in :class:`~rydberg_qrc.reservoir.RydbergReservoir`. This class
is the tool to *explore* that trade-off.
"""

import numpy as np
from scipy.linalg import expm

from .hamiltonian import RydbergHamiltonian
from .observables import config_occupations


class MeasurementFeedbackReservoir:
    def __init__(self, n=2, m=2, a=1.0, b=1.0, C6=1.0, tau=1.0,
                 omega0=1.0, delta0=0.0, input_scale=1.0, feedback_gain=0.0,
                 encode="delta", restart="collapse"):
        if encode not in ("delta", "omega"):
            raise ValueError("encode must be 'delta' or 'omega'")
        if restart not in ("ground", "collapse"):
            raise ValueError("restart must be 'ground' or 'collapse'")
        self.H = RydbergHamiltonian(n, m, a, b, C6)
        self.tau = tau
        self.omega0 = omega0
        self.delta0 = delta0
        self.input_scale = input_scale
        self.feedback_gain = feedback_gain
        self.encode = encode
        self.restart = restart
        self._occ = config_occupations(self.H.num_sites)  # (dim, num_sites)

    @property
    def num_sites(self):
        return self.H.num_sites

    @property
    def dim(self):
        return self.H.dim

    def drive(self, signal, u):
        """Drive parameters for a feedback ``signal`` (scalar) and input ``u``.

        Additive in both channels; ``input_scale`` is an angular rate (rad/us).
        """
        fb = self.feedback_gain * signal
        if self.encode == "delta":
            return self.omega0, self.delta0 + self.input_scale * u + fb
        return self.omega0 + self.input_scale * u + fb, self.delta0

    def _unitary(self, signal, u):
        omega, delta = self.drive(signal, u)
        return expm(-1j * self.H.matrix(omega, delta) * self.tau)

    def transition_matrix(self, u):
        """Markov transition matrix ``T[c, c'] = P(c | c')`` for input ``u``.

        Column ``c'`` is the outcome distribution when the previous measured
        configuration was ``c'`` (which sets the feedback signal, and -- for
        ``restart='collapse'`` -- the initial state). Without feedback and with
        ``restart='collapse'`` this is ``|U|**2``, which is doubly stochastic
        (fixed point = uniform). With ``restart='ground'`` every column equals
        ``|U e_0|**2`` -- rank one and column stochastic but *not* doubly
        stochastic; the chain reaches that distribution in a single step. With
        feedback the matrix stays column stochastic but generally neither.
        """
        D = self.dim
        signals = self._occ.mean(axis=1)
        T = np.empty((D, D))
        cache = {}
        for cp in range(D):
            sig = signals[cp]
            U = cache.get(sig)
            if U is None:
                U = cache[sig] = self._unitary(sig, u)
            init = 0 if self.restart == "ground" else cp
            T[:, cp] = np.abs(U[:, init]) ** 2
        return T

    def run_trajectory(self, inputs, rng=None):
        """Sample one measurement trajectory (one experimental run).

        Returns the ``(len(inputs), num_sites)`` array of measured occupations.
        """
        rng = np.random.default_rng() if rng is None else rng
        inputs = np.asarray(inputs, dtype=float)
        D = self.dim
        c = 0                       # current configuration index (ground = 0)
        signal = 0.0                # no measurement yet -> no feedback
        out = np.empty((len(inputs), self.num_sites))
        for k, u in enumerate(inputs):
            U = self._unitary(signal, u)
            init = 0 if self.restart == "ground" else c
            prob = np.abs(U[:, init]) ** 2
            prob /= prob.sum()
            c = rng.choice(D, p=prob)
            out[k] = self._occ[c]
            signal = out[k].mean()
        return out

    def run_ensemble(self, inputs, p0=None):
        """Exact configuration distribution and mean occupations (small systems).

        Propagates ``p_{k+1} = T(u_k) p_k`` and returns the
        ``(len(inputs), num_sites)`` array of mean occupations ``<n_i>_k``.
        """
        inputs = np.asarray(inputs, dtype=float)
        p = np.zeros(self.dim) if p0 is None else np.asarray(p0, dtype=float)
        if p0 is None:
            p[0] = 1.0
        means = np.empty((len(inputs), self.num_sites))
        for k, u in enumerate(inputs):
            p = self.transition_matrix(u) @ p
            means[k] = self._occ.T @ p
        return means
