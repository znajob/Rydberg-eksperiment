"""Probe one config on the Santa Fe laser one-step prediction task.

Single Hamiltonian quench per input step (TrajectoryReservoir baseline), with
FULL Pauli-Z correlator features (1 + 4 + 6 + 4 + 1 = 16 per measurement).
meas_every M=4, tau=0.5, damp_prob=0.05, encode='delta', n_shots=1000.
"""

import sys, time
from itertools import combinations
from pathlib import Path

import numpy as np

PROJ = Path("/home/bojanz/projekti/TN-QRC/Rydberg eksperiment")
sys.path.insert(0, str(PROJ))

from rydberg_qrc import TrajectoryReservoir
from rydberg_qrc.train import ridge_fit, predict
from rydberg_qrc.evolution import unitary_eigh


# -------------------- data --------------------
series = np.load(PROJ / "data" / "santa_fe_laser.npy").astype(float).ravel()
series = (series - series.min()) / (series.max() - series.min())
SLICE_START = 1000
N_USE = 1600
TRAIN_FRAC = 0.7
seg = series[SLICE_START:SLICE_START + N_USE]
print(f"seg len={len(seg)}, range=[{seg.min():.3f}, {seg.max():.3f}]")

# -------------------- reservoir --------------------
MEAS_EVERY = 4
DAMP_PROB = 0.05
ENCODE = "delta"
N_SHOTS = 1000

res = TrajectoryReservoir(
    n=2, m=2, a=1.0, b=1.0, C6=2.0,
    omega0=1.0, delta0=0.0,
    input_scale=2.0, tau=0.5,
    meas_every=MEAS_EVERY,
    damp_prob=DAMP_PROB,
    encode=ENCODE,
)
print(f"sites={res.num_sites}, dim={res.dim}, meas_every={res.meas_every}, "
      f"damp_prob={res.damp_prob}, encode={res.encode!r}")


# -------------------- full Pauli-Z correlator features --------------------
N_SITES = res.num_sites

# Precompute index subsets for the full <Z_S> Pauli correlators.
SUBSETS = []
for r in range(1, N_SITES + 1):
    for S in combinations(range(N_SITES), r):
        SUBSETS.append(np.array(S, dtype=int))
PHI_DIM = 1 + len(SUBSETS)  # bias + (2^N - 1) = 1 + 15 = 16 for N=4


def run_mean_full_z(reservoir, inputs, n_shots, rng):
    """Run n_shots single-quench trajectories with meas_every=M and return the
    (n_meas, 1 + 2^N - 1) full Pauli-Z correlator feature matrix.

    Vectorized over shots: keep an (n_shots, dim) state array and apply each
    per-input unitary as psi @ U.T, then sample, damp, and re-prepare per shot.
    """
    M = reservoir.meas_every
    n_meas = len(inputs) // M
    dim = reservoir.dim
    shifts = reservoir._shifts

    U_seq = [unitary_eigh(reservoir.H.matrix(*reservoir.drive_params(u)),
                          reservoir.tau) for u in inputs]

    psi = np.zeros((n_shots, dim), dtype=complex)
    psi[:, 0] = 1.0

    Phi = np.empty((n_meas, PHI_DIM))
    for k in range(n_meas):
        for j in range(M):
            psi = psi @ U_seq[k * M + j].T
        prob = np.abs(psi) ** 2
        prob /= prob.sum(axis=1, keepdims=True)
        cdf = np.cumsum(prob, axis=1)
        r = rng.random((n_shots, 1))
        cs = (cdf < r).sum(axis=1)
        bits = ((cs[:, None] >> shifts) & 1).astype(float)
        if reservoir.damp_prob > 0.0:
            flip = (bits == 1) & (rng.random(bits.shape) < reservoir.damp_prob)
            bits = np.where(flip, 0.0, bits)
        # Z = 2n - 1 with n in {0, 1}
        z = 2.0 * bits - 1.0
        feats = [1.0]
        for S in SUBSETS:
            prod = z[:, S[0]].copy()
            for s in S[1:]:
                prod = prod * z[:, s]
            feats.append(float(prod.mean()))
        Phi[k] = feats
        # collapse and re-prepare to product bitstring
        psi[:] = 0.0
        idx = (bits.astype(int) * (1 << shifts)).sum(axis=1)
        psi[np.arange(n_shots), idx] = 1.0
    return Phi


t0 = time.time()
rng = np.random.default_rng(0)
PHI = run_mean_full_z(res, seg, n_shots=N_SHOTS, rng=rng)
t_emb = time.time() - t0
n_meas = len(PHI)
print(f"PHI shape={PHI.shape}, expected ({len(seg)//MEAS_EVERY}, {PHI_DIM})")
print(f"embedding wall = {t_emb:.1f} s")
print(f"PHI[:, 0] bias constant 1: {np.allclose(PHI[:, 0], 1.0)}")
print(f"<Z_i> range: {PHI[:, 1:1+N_SITES].min():.3f} .. {PHI[:, 1:1+N_SITES].max():.3f}")


# -------------------- (k, lam) sweep --------------------
def windowed(Phi, k):
    return np.stack([Phi[t - k + 1:t + 1].ravel() for t in range(k - 1, len(Phi))])


def nmse(yt, yp):
    return float(np.mean((yt - yp) ** 2) / np.var(yt))


k_grid = [2, 4, 8, 12, 16, 24, 32, 48]
lam_grid = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

TE = np.full((len(k_grid), len(lam_grid)), np.nan)
TR = np.full((len(k_grid), len(lam_grid)), np.nan)

M = MEAS_EVERY
print("starting sweep", flush=True)
for i, k in enumerate(k_grid):
    t_k0 = time.time()
    # y[j] = seg[(j+k)*M]; windowed row j uses PHI rows j..j+k-1.
    X_full = windowed(PHI, k)              # shape (n_meas - k + 1, k * PHI_DIM)
    n_samples_full = X_full.shape[0]
    j_idx = np.arange(n_samples_full)
    target_indices = (j_idx + k) * M
    valid = target_indices < len(seg)
    X = X_full[valid]
    y = seg[target_indices[valid]]
    if len(X) < 50:
        print(f"  k={k:3d}  skipped (too few samples)", flush=True)
        continue
    ntr = int(TRAIN_FRAC * len(X))
    for jj, lam in enumerate(lam_grid):
        w = ridge_fit(X[:ntr], y[:ntr], lam=lam)
        TR[i, jj] = nmse(y[:ntr], predict(X[:ntr], w))
        TE[i, jj] = nmse(y[ntr:], predict(X[ntr:], w))
    print(f"  k={k:3d}  X.shape={X.shape}  wall={time.time()-t_k0:.2f}s", flush=True)

print()
print("test NMSE (rows=k, cols=lambda):")
print("    k|lam " + "".join(f" {l:>9.1e}" for l in lam_grid))
for i, k in enumerate(k_grid):
    print(f"   {k:>5d}  " + "".join(f" {TE[i, jj]:>9.4f}" for jj in range(len(lam_grid))))

i_best, j_best = np.unravel_index(np.nanargmin(TE), TE.shape)
K_BEST = int(k_grid[i_best])
LAM_BEST = float(lam_grid[j_best])
TE_BEST = float(TE[i_best, j_best])
TR_BEST = float(TR[i_best, j_best])
print()
print(f"BEST: k={K_BEST}, lambda={LAM_BEST:.1e}, "
      f"train NMSE={TR_BEST:.4f}, test NMSE={TE_BEST:.4f}")

print()
print("RESULT_test_nmse =", TE_BEST)
print("RESULT_train_nmse =", TR_BEST)
print("RESULT_best_k =", K_BEST)
print("RESULT_best_lam =", LAM_BEST)
print("RESULT_n_meas =", int(n_meas))
print("RESULT_phi_dim =", int(PHI_DIM))
