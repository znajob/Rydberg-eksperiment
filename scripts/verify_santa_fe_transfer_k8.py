"""Verify robustness of Santa Fe transfer config (K=8 multiplexed) across seeds and slices.

Config:
  K=8 (multiplexed sub-quenches per input step, MultiplexedTraj pattern),
  full_correlators=false (standard 11 features: 1 bias + 4 <n_i> + 6 <n_i n_j>),
  meas_every=1, anchor_seed=0.
Reservoir base params (Section 2 of santa_fe_trajectory.ipynb):
  n=m=2, a=b=1, C6=2.0, omega0=1.0, delta0=0.0,
  tau=0.5, input_scale=2.0, damp_prob=0.05.
n_shots=1000.

ENCODING (IMPORTANT): this script tests a DUAL-CHANNEL encoding, distinct
from the notebook's encode='delta' config. The multiplexed reservoir uses
K=8 sub-pulses of duration tau/K each; anchors (alpha_o, beta_o, alpha_d,
beta_d) are drawn once from a fixed RNG (anchor_seed=0) and held fixed across
all trials, and the input enters BOTH drive channels:

  omega_k = omega0 * (1 + alpha_o[k] + beta_o[k] * (input_scale * u))
  delta_k = delta0 + alpha_d[k] + beta_d[k] * (input_scale * u)

The per-sub-pulse Omega therefore swings with the input by up to ~88% here --
do not read these results as a verification of the detuning-only encoding.
(An earlier header incorrectly labelled this encode='delta'.)

For each trial: sweep (k, lambda) on a VALIDATION split held out of the
training block, refit on the full training block, single test evaluation.
(An earlier version selected on the test tail and reported that minimum --
optimistically biased; regenerate any older result JSON.)

After every input step (meas_every=1) we collapse onto computational basis
and apply per-bit classical amplitude damping (damp_prob=0.05) before
re-initialising.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/bojanz/projekti/TN-QRC/Rydberg eksperiment")
sys.path.insert(0, str(ROOT))

from rydberg_qrc.hamiltonian import RydbergHamiltonian
from rydberg_qrc.evolution import unitary_eigh
from rydberg_qrc.train import ridge_fit, predict


class MultiplexedTrajStd:
    """Multiplexed sub-pulse trajectory reservoir with STANDARD correlator features.

    Standard correlators: 1 bias + num_sites <n_i> + binom(num_sites, 2) <n_i n_j>.
    For 2x2 (= 4 sites) this is 1 + 4 + 6 = 11 features.
    """

    def __init__(self, n=2, m=2, a=1.0, b=1.0, C6=2.0,
                 omega0=1.0, delta0=0.0, input_scale=1.0,
                 tau=1.0, K=8, damp_prob=0.05, anchor_seed=0):
        self.H = RydbergHamiltonian(n, m, a, b, C6)
        self.omega0 = omega0
        self.delta0 = delta0
        self.input_scale = input_scale
        self.tau = tau
        self.K = K
        self.damp_prob = damp_prob
        self.num_sites = self.H.num_sites
        self.dim = self.H.dim
        self._shifts = np.arange(self.num_sites - 1, -1, -1)

        rng = np.random.default_rng(anchor_seed)
        # Fixed random anchors (Monzani-style random ESN weights, narma_monzani pattern).
        self.alpha_d = rng.normal(0.0, 1.0, K)         # delta baseline
        self.beta_d = rng.normal(0.0, 2.0, K)          # delta input slope
        self.alpha_o = rng.normal(0.0, 0.3, K)         # omega multiplier shift
        self.beta_o = rng.normal(0.0, 0.5, K)          # omega multiplier input slope

    def step_unitary(self, u):
        dt = self.tau / self.K
        U = np.eye(self.dim, dtype=complex)
        u_eff = self.input_scale * u
        for k in range(self.K):
            omega = self.omega0 * (1.0 + self.alpha_o[k] + self.beta_o[k] * u_eff)
            delta = self.delta0 + self.alpha_d[k] + self.beta_d[k] * u_eff
            U = unitary_eigh(self.H.matrix(omega, delta), dt) @ U
        return U

    def run_mean(self, inputs, n_shots, rng):
        """Average over n_shots trajectories; return (T, 11) standard-correlator features."""
        T = len(inputs)
        # Pre-compute per-input unitaries once (input-dependent only).
        U_seq = [self.step_unitary(u) for u in inputs]

        psi = np.zeros((n_shots, self.dim), dtype=complex)
        psi[:, 0] = 1.0

        iu = np.triu_indices(self.num_sites, 1)
        n_features = 1 + self.num_sites + self.num_sites * (self.num_sites - 1) // 2
        out = np.empty((T, n_features))

        for t in range(T):
            psi = psi @ U_seq[t].T
            prob = np.abs(psi) ** 2
            prob /= prob.sum(axis=1, keepdims=True)
            cdf = np.cumsum(prob, axis=1)
            r = rng.random((n_shots, 1))
            cs = (cdf < r).sum(axis=1)
            bits = ((cs[:, None] >> self._shifts) & 1).astype(float)

            if self.damp_prob > 0.0:
                flip = (bits == 1) & (rng.random(bits.shape) < self.damp_prob)
                bits = np.where(flip, 0.0, bits)

            # STANDARD correlator features: bias, <n_i>, <n_i n_j>
            n_mean = bits.mean(axis=0)
            corr = (bits[:, :, None] * bits[:, None, :]).mean(axis=0)
            row = np.concatenate(([1.0], n_mean, corr[iu[0], iu[1]]))
            out[t] = row

            # Re-prepare each shot to its measured (post-damping) classical state.
            psi[:] = 0.0
            idx = (bits.astype(int) * (1 << self._shifts)).sum(axis=1)
            psi[np.arange(n_shots), idx] = 1.0

        return out


def windowed(Phi, k):
    return np.stack([Phi[t - k + 1: t + 1].ravel() for t in range(k - 1, len(Phi))])


def targets_for_window(seg, k):
    """With meas_every=1, target for row t (t = k-1, ..., len(seg)-2) is seg[t+1]."""
    return seg[k: len(seg)]


def nmse(yt, yp):
    var = np.var(yt)
    if var == 0.0:
        return float("inf")
    return float(np.mean((yt - yp) ** 2) / var)


def main():
    series = np.load(ROOT / "data" / "santa_fe_laser.npy").astype(float).ravel()
    series = (series - series.min()) / (series.max() - series.min())

    N_USE = 1600
    TRAIN_FRAC = 0.7
    MEAS_EVERY = 1
    N_SHOTS = 1000
    K = 8
    ANCHOR_SEED = 0

    k_grid = [2, 4, 8, 12, 16, 24, 32, 48]
    lam_grid = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

    seeds = [0, 1, 2]
    slice_starts = [1000, 3000]

    trials = []
    for seed in seeds:
        for slice_start in slice_starts:
            t0 = time.time()
            seg = series[slice_start:slice_start + N_USE]

            res = MultiplexedTrajStd(
                n=2, m=2, a=1.0, b=1.0, C6=2.0,
                omega0=1.0, delta0=0.0, input_scale=2.0,
                tau=0.5, K=K, damp_prob=0.05, anchor_seed=ANCHOR_SEED,
            )

            PHI = res.run_mean(seg, n_shots=N_SHOTS,
                               rng=np.random.default_rng(seed))
            print(f"[seed={seed} slice={slice_start}] PHI={PHI.shape} "
                  f"emb={time.time()-t0:.1f}s")

            # Select (k, lambda) on a validation tail held out of the
            # training block; the test tail is never touched by selection.
            best = dict(va=np.inf, k=None, lam=None)
            for k in k_grid:
                # Use PHI[:-1] so target seg[t+1] aligns (last row has no t+1).
                X = windowed(PHI[:-1], k)
                y = targets_for_window(seg, k)
                # Truncate to matching length.
                n = min(len(X), len(y))
                X, y = X[:n], y[:n]
                if n < 50:
                    continue
                ntr = int(TRAIN_FRAC * n)
                nfit = int(0.8 * ntr)
                for lam in lam_grid:
                    w = ridge_fit(X[:nfit], y[:nfit], lam=lam)
                    va = nmse(y[nfit:ntr], predict(X[nfit:ntr], w))
                    if va < best["va"]:
                        best = dict(va=va, k=k, lam=lam)

            # Refit on the full training block; single test evaluation.
            k, lam = best["k"], best["lam"]
            X = windowed(PHI[:-1], k)
            y = targets_for_window(seg, k)
            n = min(len(X), len(y))
            X, y = X[:n], y[:n]
            ntr = int(TRAIN_FRAC * n)
            w = ridge_fit(X[:ntr], y[:ntr], lam=lam)
            tr = nmse(y[:ntr], predict(X[:ntr], w))
            te = nmse(y[ntr:], predict(X[ntr:], w))

            trial = dict(
                seed=int(seed),
                slice_start=int(slice_start),
                best_k=int(k),
                best_lam=float(lam),
                val_nmse=float(best["va"]),
                train_nmse=float(tr),
                test_nmse=float(te),
            )
            print(f"  -> best k={trial['best_k']} lam={trial['best_lam']:.1e} "
                  f"train={trial['train_nmse']:.4f} test={trial['test_nmse']:.4f} "
                  f"({time.time()-t0:.1f}s total)")
            trials.append(trial)

    test_arr = np.array([t["test_nmse"] for t in trials])
    summary = dict(
        trials=trials,
        median_test_nmse=float(np.median(test_arr)),
        min_test_nmse=float(test_arr.min()),
        max_test_nmse=float(test_arr.max()),
        stable=bool((test_arr.max() - test_arr.min()) < 0.15),
    )

    out = ROOT / "scripts" / "verify_santa_fe_transfer_k8_result.json"
    out.write_text(json.dumps(summary, indent=2))
    print("\nSUMMARY:")
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
