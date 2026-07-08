"""High-level quantum reservoir built on the driven Rydberg grid.

A scalar input series is injected through the global drive parameters
(``Delta`` by default, optionally ``Omega``). Each input value is held for a
fixed quench time ``tau`` during which the closed system evolves unitarily;
readout features are collected after every step.
"""

import numpy as np

from .hamiltonian import RydbergHamiltonian
from .evolution import propagate_constant
from .observables import feature_vector
from .operators import ground_state
from . import parameters as P


class RydbergReservoir:
    def __init__(
        self,
        n=2,
        m=2,
        a=1.0,
        b=1.0,
        C6=1.0,
        tau=1.0,
        omega0=1.0,
        delta0=0.0,
        input_scale=1.0,
        encode="delta",
        include_correlations=True,
        delta_local=None,
    ):
        if encode not in ("delta", "omega"):
            raise ValueError("encode must be 'delta' or 'omega'")
        self.H = RydbergHamiltonian(n, m, a, b, C6)
        self.tau = tau
        self.omega0 = omega0
        self.delta0 = delta0
        self.input_scale = input_scale
        self.encode = encode
        self.include_correlations = include_correlations
        # Static site-dependent detuning offsets (rad/us). Breaking the grid's
        # permutation symmetry this way (experimentally: per-trap light shifts)
        # is the single largest capacity lever on a square 2x2: it lifts the
        # feature-rank collapse caused by identical <n_i> under global drive.
        self.delta_local = (None if delta_local is None
                            else np.asarray(delta_local, dtype=float))

    @classmethod
    def from_physical(cls, n=2, m=2, a_um=8.0, b_um=9.0, state="70S",
                      omega_mhz=2.0, delta0_mhz=1.0, input_scale_mhz=3.0,
                      tau_us=0.1, n_atoms=None, encode="delta",
                      include_correlations=True, delta_local_mhz=None):
        """Build a reservoir from physical units (um, MHz, us).

        Frequencies are converted to angular rates (rad/us) and distances kept
        in um, so the internal Hamiltonian is consistent with ``exp(-i H t)``
        for ``t`` in us. Defaults follow the Bernien (2017) operating point;
        see :mod:`rydberg_qrc.parameters`.

        ``n_atoms`` (atoms per trap) selects the superatom regime: in the
        single-excitation blockade limit each cloud acts as a two-level site
        with collective Rabi ``sqrt(n_atoms) * Omega`` (Dudin 2012, Honer 2011),
        so the per-site drive is enhanced accordingly. ``None`` => single atom.

        ``delta_local_mhz`` (length-``n*m``, optional) adds static per-site
        detuning offsets, e.g. a ladder ``[0, 2, 4, 6]`` MHz, to break the
        grid's permutation symmetry (per-trap light shifts).
        """
        omega = P.mhz(omega_mhz)
        if n_atoms is not None:
            omega = P.collective_rabi(omega, n_atoms)
        return cls(
            n=n, m=m, a=a_um, b=b_um, C6=P.c6_angular(state),
            tau=tau_us, omega0=omega, delta0=P.mhz(delta0_mhz),
            input_scale=P.mhz(input_scale_mhz), encode=encode,
            include_correlations=include_correlations,
            delta_local=None if delta_local_mhz is None else P.mhz(delta_local_mhz),
        )

    @property
    def num_sites(self):
        return self.H.num_sites

    def drive_params(self, u):
        """Map an input value ``u`` to the (omega, delta) used for that step.

        Both encodings are additive with ``input_scale`` an angular rate
        (rad/us): ``delta = delta0 + input_scale*u`` or
        ``omega = omega0 + input_scale*u``. (The omega branch used to be the
        multiplicative ``omega0*(1 + input_scale*u)``, which silently treated
        the rad/us ``input_scale`` from :meth:`from_physical` as a
        dimensionless modulation depth — a ~2*pi overdrive.)
        """
        if self.encode == "delta":
            return self.omega0, self.delta0 + self.input_scale * u
        return self.omega0 + self.input_scale * u, self.delta0

    def step(self, psi, u):
        """Inject one input value and return the evolved state."""
        omega, delta = self.drive_params(u)
        H = self.H.matrix(omega, delta, delta_local=self.delta_local)
        return propagate_constant(psi, H, self.tau)

    def features(self, psi):
        return feature_vector(
            psi, self.H, include_correlations=self.include_correlations
        )

    def run(self, inputs, psi0=None, washout=0, return_states=False):
        """Drive the reservoir with a sequence and collect features.

        Returns the ``(len(inputs) - washout, n_features)`` design matrix. The
        first ``washout`` steps are discarded to let initial-condition memory
        fade. With ``return_states=True`` the post-step states are also returned.
        """
        psi = ground_state(self.num_sites) if psi0 is None else np.asarray(psi0, dtype=complex)
        feats, states = [], []
        for u in inputs:
            psi = self.step(psi, u)
            feats.append(self.features(psi))
            if return_states:
                states.append(psi.copy())
        X = np.array(feats)[washout:]
        if return_states:
            return X, states[washout:]
        return X

    def run_windowed(self, inputs, window, multiplex=True, psi0=None,
                     probe_last=None):
        """Restart protocol: a finite-memory reservoir for closed dynamics.

        For each time ``t`` the system is reset to ``psi0`` (ground state by
        default) and driven with the ``window`` most recent inputs
        ``inputs[t-window+1 : t+1]``. Because a closed (unitary) reservoir has
        no fading memory, this restart explicitly bounds the memory to
        ``window`` steps; once Lindblad dissipation is added, the continuous
        :meth:`run` will provide intrinsic fading memory instead.

        With ``multiplex=True`` (temporal multiplexing) features are collected
        after every step inside the window and concatenated, which greatly
        improves the linear-readout capacity. **Experimental cost:** a
        destructive readout ends the run, so in the experiment every probed
        in-window step needs its own restarted-and-replayed sequence set —
        full multiplexing costs ``window * shots`` sequences per output row.
        ``probe_last=p`` collects features only after the last ``p`` in-window
        steps (late probes carry most of the recoverable information): at
        ``window=5``, ``probe_last=3`` keeps ~96% of the exact memory capacity
        at 60% of the cost, ``probe_last=2`` ~89% at 40%.

        Returns the ``(len(inputs) - window + 1, n_features)`` design matrix;
        row ``i`` corresponds to time ``t = window - 1 + i`` (last input fed is
        ``inputs[t]``). Use :func:`windowed_target` to build aligned targets.
        """
        inputs = np.asarray(inputs, dtype=float)
        if len(inputs) < window:
            raise ValueError(
                f"need len(inputs) >= window ({window}), got {len(inputs)}")
        if probe_last is not None:
            if not multiplex:
                raise ValueError("probe_last requires multiplex=True")
            if not 1 <= probe_last <= window:
                raise ValueError(f"probe_last must be in 1..{window}")
        probe_from = window - (window if probe_last is None else probe_last)
        base = ground_state(self.num_sites) if psi0 is None else np.asarray(psi0, dtype=complex)
        rows = []
        for t in range(window - 1, len(inputs)):
            psi = base.copy()
            win_feats = []
            for j, k in enumerate(range(t - window + 1, t + 1)):
                psi = self.step(psi, inputs[k])
                if multiplex and j >= probe_from:
                    win_feats.append(self.features(psi))
            rows.append(np.concatenate(win_feats) if multiplex else self.features(psi))
        return np.array(rows)


def windowed_target(inputs, window, delay):
    """Target series aligned with :meth:`RydbergReservoir.run_windowed` rows.

    Returns ``inputs[t - delay]`` for ``t = window-1 .. len-1``. A delay of 0
    is the most recent input fed; ``delay = window-1`` is the earliest input
    still inside the window; ``delay >= window`` lies outside it.

    For ``delay >= window`` the first ``delay - window + 1`` rows have no past
    input at that lag; their index is clamped to ``inputs[0]`` (previously the
    negative index silently wrapped around and returned *future* end-of-series
    values as past-recall targets).
    """
    inputs = np.asarray(inputs, dtype=float)
    t = np.arange(window - 1, len(inputs))
    return inputs[np.maximum(t - delay, 0)]
