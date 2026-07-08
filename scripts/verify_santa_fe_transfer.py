"""Verify robustness of the Santa Fe transfer config across seeds and slices.

Config under test:
  K=8 multiplexed sub-pulses per input step (MultiplexedTraj pattern from
  notebooks/narma_monzani.ipynb), full Pauli-Z correlators (16 features
  on 4 sites), meas_every=4, anchor_seed=0.
Reservoir params (Section 2 of santa_fe_trajectory.ipynb):
  omega0=1.0, delta0=0.0, n=m=2, a=b=1, C6=2.0, tau=0.5,
  input_scale=2.0, encode='delta', damp_prob=0.05.
n_shots=1000.

Trials: cross product of {seeds 0,1,2} x {slice_start 1000, 3000},
each slice length 1600.

For each trial: sweep (k, lambda) on a VALIDATION split held out of the
training block, refit the selected model on the full training block, and
report a single evaluation on the untouched test tail.

NOTE: an earlier version of this script selected (k, lambda) by minimizing
the TEST NMSE and reported that minimum -- an optimistic bias of ~0.10-0.15
NMSE (honest selection gives ~0.75-0.80 where the leaky protocol reported
~0.65). Any verify_santa_fe_transfer_result.json generated before this fix
carries that bias and must be regenerated.

Aggregate: median/min/max test NMSE; stable iff (max - min) < 0.15.
"""

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path("/home/bojanz/projekti/TN-QRC/Rydberg eksperiment")
sys.path.insert(0, str(ROOT))

from rydberg_qrc.hamiltonian import RydbergHamiltonian
from rydberg_qrc.evolution import unitary_eigh
from rydberg_qrc.train import ridge_fit, predict


# ---------- features: all <Z_S> on N sites (16 dim for N=4) ----------
def full_correlator_features(bits):
    """All nonempty <Z_S> with Z = 2n - 1, plus a leading bias 1.
    Returns (2**N,) array."""
    _, n_sites = bits.shape
    z = 2.0 * bits - 1.0
    feats = [1.0]
    for r in range(1, n_sites + 1):
        for S in combinations(range(n_sites), r):
            prod = z[:, S[0]].copy()
            for s in S[1:]:
                prod = prod * z[:, s]
            feats.append(prod.mean())
    return np.array(feats)


# -------------- multiplexed sub-pulse trajectory reservoir -----------
class MultiplexedTraj:
    """K-sub-quench reservoir; one projective measurement every
    `meas_every` micro-inputs.

    Anchors (alpha_*, beta_*) are random but fixed per `anchor_seed`,
    analogous to ESN random weights.
    """

    def __init__(self, n=2, m=2, a=1.0, b=1.0, C6=2.0,
                 omega0=1.0, delta0=0.0, input_scale=2.0,
                 tau=0.5, K=8, meas_every=4,
                 damp_prob=0.05, encode='delta', anchor_seed=0):
        self.H = RydbergHamiltonian(n, m, a, b, C6)
        self.omega0 = omega0
        self.delta0 = delta0
        self.input_scale = input_scale
        self.tau = tau
        self.K = K
        self.meas_every = meas_every
        self.damp_prob = damp_prob
        self.encode = encode
        self.num_sites = self.H.num_sites
        self.dim = self.H.dim
        self._shifts = np.arange(self.num_sites - 1, -1, -1)

        rng = np.random.default_rng(anchor_seed)
        self.alpha_d = rng.normal(0.0, 1.0, K)
        self.beta_d = rng.normal(0.0, 2.0, K)
        self.alpha_o = rng.normal(0.0, 0.3, K)
        self.beta_o = rng.normal(0.0, 0.5, K)

    def step_unitary(self, u):
        """U(u_t) = product of K Rydberg sub-quench unitaries with duration tau/K.

        u modulates the chosen channel (encode='delta' or 'omega'); the
        anchored coefficients in the *other* channel give the per-sub-pulse
        variety that makes the multiplexed quench effectively deep.
        """
        dt = self.tau / self.K
        U = np.eye(self.dim, dtype=complex)
        for k in range(self.K):
            if self.encode == 'delta':
                omega = self.omega0 * (1.0 + self.alpha_o[k])
                delta = (self.delta0 + self.alpha_d[k]
                         + self.beta_d[k] * self.input_scale * u)
            else:  # 'omega'
                omega = self.omega0 * (1.0 + self.alpha_o[k]
                                       + self.beta_o[k] * self.input_scale * u)
                delta = self.delta0 + self.alpha_d[k]
            U = unitary_eigh(self.H.matrix(omega, delta), dt) @ U
        return U

    def run_mean(self, inputs, n_shots, rng):
        """Run n_shots trajectories. Measure every meas_every inputs.
        Returns (T // meas_every, 2**N) feature matrix (one row per measurement)."""
        T = len(inputs)
        M = self.meas_every
        U_seq = [self.step_unitary(u) for u in inputs]

        psi = np.zeros((n_shots, self.dim), dtype=complex)
        psi[:, 0] = 1.0
        n_meas = T // M
        n_feat = 1 << self.num_sites  # bias + (2**N - 1) Z-correlators
        out = np.empty((n_meas, n_feat))

        for kmac in range(n_meas):
            for tt in range(kmac * M, (kmac + 1) * M):
                psi = psi @ U_seq[tt].T
            prob = np.abs(psi) ** 2
            prob /= prob.sum(axis=1, keepdims=True)
            cdf = np.cumsum(prob, axis=1)
            r = rng.random((n_shots, 1))
            cs = (cdf < r).sum(axis=1)
            bits = ((cs[:, None] >> self._shifts) & 1).astype(float)
            if self.damp_prob > 0.0:
                flip = (bits == 1) & (rng.random(bits.shape) < self.damp_prob)
                bits = np.where(flip, 0.0, bits)
            out[kmac] = full_correlator_features(bits)
            psi[:] = 0.0
            idx = (bits.astype(int) * (1 << self._shifts)).sum(axis=1)
            psi[np.arange(n_shots), idx] = 1.0
        return out


# --------------------------- readout utils ---------------------------
def windowed(Phi, k):
    return np.stack([Phi[t - k + 1: t + 1].ravel() for t in range(k - 1, len(Phi))])


def macro_targets(seg, k, n_meas, M):
    return seg[k * M: n_meas * M: M]


def nmse(yt, yp):
    return float(np.mean((yt - yp) ** 2) / np.var(yt))


# ------------------------------ trial --------------------------------
def run_trial(series, seed, slice_start,
              n_use=1600, n_shots=1000, train_frac=0.7):
    seg = series[slice_start:slice_start + n_use]

    res = MultiplexedTraj(
        n=2, m=2, a=1.0, b=1.0, C6=2.0,
        omega0=1.0, delta0=0.0, input_scale=2.0,
        tau=0.5, K=8, meas_every=4,
        damp_prob=0.05, encode='delta', anchor_seed=0,
    )

    t0 = time.time()
    rng = np.random.default_rng(seed)
    PHI = res.run_mean(seg, n_shots=n_shots, rng=rng)
    n_meas = len(PHI)
    t_emb = time.time() - t0

    k_grid = [2, 4, 8, 12, 16, 24, 32, 48]
    lam_grid = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

    # Select (k, lambda) on a validation tail held out of the TRAINING block
    # (last 20% of it); the test tail is never touched during selection.
    best = dict(va=np.inf, k=None, lam=None)
    for k in k_grid:
        X = windowed(PHI[:-1], k)
        y = macro_targets(seg, k, n_meas, res.meas_every)
        if len(X) < 50:
            continue
        ntr = int(train_frac * len(X))
        nfit = int(0.8 * ntr)
        for lam in lam_grid:
            w = ridge_fit(X[:nfit], y[:nfit], lam=lam)
            va = nmse(y[nfit:ntr], predict(X[nfit:ntr], w))
            if va < best['va']:
                best = dict(va=va, k=int(k), lam=float(lam))

    # Refit the selected model on the full training block; single test eval.
    k, lam = best['k'], best['lam']
    X = windowed(PHI[:-1], k)
    y = macro_targets(seg, k, n_meas, res.meas_every)
    ntr = int(train_frac * len(X))
    w = ridge_fit(X[:ntr], y[:ntr], lam=lam)
    tr = nmse(y[:ntr], predict(X[:ntr], w))
    te = nmse(y[ntr:], predict(X[ntr:], w))

    return dict(
        seed=int(seed),
        slice_start=int(slice_start),
        best_k=k,
        best_lam=lam,
        val_nmse=float(best['va']),
        train_nmse=float(tr),
        test_nmse=float(te),
        wall_embed_s=t_emb,
    )


def main():
    series = np.load(ROOT / "data" / "santa_fe_laser.npy").astype(float).ravel()
    series = (series - series.min()) / (series.max() - series.min())

    seeds = [0, 1, 2]
    slice_starts = [1000, 3000]

    trials = []
    for slice_start in slice_starts:
        for seed in seeds:
            t0 = time.time()
            r = run_trial(series, seed, slice_start)
            r['wall_total_s'] = time.time() - t0
            print(
                f"slice={slice_start} seed={seed}: "
                f"best k={r['best_k']:>2d} lam={r['best_lam']:.1e} "
                f"train={r['train_nmse']:.4f} test={r['test_nmse']:.4f} "
                f"wall={r['wall_total_s']:.1f}s (emb {r['wall_embed_s']:.1f}s)",
                flush=True,
            )
            trials.append(r)

    tes = np.array([t['test_nmse'] for t in trials])
    summary = dict(
        trials=[
            dict(
                seed=t['seed'],
                slice_start=t['slice_start'],
                best_k=t['best_k'],
                best_lam=t['best_lam'],
                train_nmse=t['train_nmse'],
                test_nmse=t['test_nmse'],
            )
            for t in trials
        ],
        median_test_nmse=float(np.median(tes)),
        min_test_nmse=float(tes.min()),
        max_test_nmse=float(tes.max()),
        stable=bool((tes.max() - tes.min()) < 0.15),
    )

    out = ROOT / "scripts" / "verify_santa_fe_transfer_result.json"
    out.write_text(json.dumps(summary, indent=2))
    print("\nSUMMARY:")
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")
    return summary


if __name__ == "__main__":
    main()
