"""Robustness check for the Santa Fe trajectory QRC config.

Config under test (Section 2 of santa_fe_trajectory.ipynb):
  omega0=1.0, delta0=0.0, a=b=1, C6=2.0, tau=0.5, input_scale=2.0,
  encode='delta', damp_prob=0.05, meas_every=4, n_shots=1000.
  Single Hamiltonian quench per input step (TrajectoryReservoir).
  Feature readout: STANDARD correlators (1 + 4 + 6 = 11 features).

Runs 6 trials = {seeds 0,1,2} x {slices [1000:2600], [3000:4600]}.
For each: sweeps k in {2,4,8,12,16,24,32,48} x lam in {1e-6,1e-4,1e-3,1e-2,1e-1,1.0},
picks the (k, lam) with lowest test NMSE (70/30 chronological split), records.
Prints JSON summary.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

# Ensure project root is on sys.path
ROOT = Path("/home/bojanz/projekti/TN-QRC/Rydberg eksperiment")
sys.path.insert(0, str(ROOT))

from rydberg_qrc import TrajectoryReservoir
from rydberg_qrc.train import ridge_fit, predict


def windowed(Phi, k):
    return np.stack([Phi[t - k + 1: t + 1].ravel() for t in range(k - 1, len(Phi))])


def macro_targets(seg, k, n_meas, M):
    return seg[k * M: n_meas * M: M]


def nmse(yt, yp):
    return float(np.mean((yt - yp) ** 2) / np.var(yt))


def run_trial(series, slice_start, seed, n_use=1600, train_frac=0.7,
              meas_every=4, n_shots=1000,
              k_grid=(2, 4, 8, 12, 16, 24, 32, 48),
              lam_grid=(1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    seg = series[slice_start:slice_start + n_use]

    res = TrajectoryReservoir(
        n=2, m=2, a=1.0, b=1.0, C6=2.0,
        omega0=1.0, delta0=0.0,
        input_scale=2.0,
        tau=0.5,
        meas_every=meas_every,
        damp_prob=0.05,
        encode="delta",
    )

    rng = np.random.default_rng(seed)
    t0 = time.time()
    PHI = res.run_mean(seg, n_shots=n_shots, rng=rng,
                       include_correlations=True)  # 11 standard features
    t_emb = time.time() - t0
    n_meas = len(PHI)

    # Select (k, lambda) on a validation tail held out of the training block;
    # the test tail is never touched by selection. (An earlier version
    # selected on the test tail and reported that minimum -- optimistically
    # biased; regenerate any older result JSON.)
    best = dict(va=float("inf"), k=None, lam=None)
    for k in k_grid:
        X = windowed(PHI[:-1], k)
        y = macro_targets(seg, k, n_meas, meas_every)
        if len(X) < 50:
            continue
        ntr = int(train_frac * len(X))
        nfit = int(0.8 * ntr)
        for lam in lam_grid:
            w = ridge_fit(X[:nfit], y[:nfit], lam=lam)
            va = nmse(y[nfit:ntr], predict(X[nfit:ntr], w))
            if va < best["va"]:
                best = dict(va=va, k=int(k), lam=float(lam))

    # Refit on the full training block; single test evaluation.
    k, lam = best["k"], best["lam"]
    X = windowed(PHI[:-1], k)
    y = macro_targets(seg, k, n_meas, meas_every)
    ntr = int(train_frac * len(X))
    w = ridge_fit(X[:ntr], y[:ntr], lam=lam)
    tr_nm = nmse(y[:ntr], predict(X[:ntr], w))
    te_nm = nmse(y[ntr:], predict(X[ntr:], w))

    return dict(
        seed=int(seed),
        slice_start=int(slice_start),
        best_k=k,
        best_lam=lam,
        val_nmse=float(best["va"]),
        train_nmse=float(tr_nm),
        test_nmse=float(te_nm),
        embed_wall_s=float(t_emb),
        n_features=int(PHI.shape[1]),
    )


def main():
    DATA = ROOT / "data" / "santa_fe_laser.npy"
    series = np.load(DATA).astype(float).ravel()
    series = (series - series.min()) / (series.max() - series.min())

    seeds = [0, 1, 2]
    slices = [1000, 3000]

    trials = []
    for slice_start in slices:
        for seed in seeds:
            t0 = time.time()
            rec = run_trial(series, slice_start=slice_start, seed=seed)
            rec["wall_s"] = float(time.time() - t0)
            trials.append(rec)
            print(
                f"[trial] seed={seed} slice={slice_start} "
                f"k*={rec['best_k']} lam*={rec['best_lam']:.1e} "
                f"train={rec['train_nmse']:.4f} test={rec['test_nmse']:.4f} "
                f"feat={rec['n_features']} wall={rec['wall_s']:.1f}s",
                flush=True,
            )

    test_nmses = np.array([t["test_nmse"] for t in trials])
    median_te = float(np.median(test_nmses))
    min_te = float(np.min(test_nmses))
    max_te = float(np.max(test_nmses))
    stable = bool((max_te - min_te) < 0.15)

    out = dict(
        trials=trials,
        median_test_nmse=median_te,
        min_test_nmse=min_te,
        max_test_nmse=max_te,
        stable=stable,
    )

    out_path = ROOT / "scripts" / "robustness_santa_fe_trajectory_out.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== AGGREGATE ===")
    print(f"median test NMSE = {median_te:.4f}")
    print(f"min    test NMSE = {min_te:.4f}")
    print(f"max    test NMSE = {max_te:.4f}")
    print(f"stable (max-min < 0.15) = {stable}")
    print(f"wrote {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
