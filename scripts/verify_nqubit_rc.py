"""Independent verification of the optimal N-qubit RC memory capacity.

The optimizer (scripts/optimize_nqubit_rc.py) computes MC *exactly* by propagating
the 2**N outcome distribution through the column-stochastic transition matrix
T(x). This script verifies that result three independent ways, for the cached
best configuration of a given N:

  1. MC convergence  -- recompute the exact MC over a grid of (sequence length,
     ridge) and check it converges to a stable value <= the bound 2**N - 1.
  2. Monte-Carlo cross-check  -- actually *simulate* the trajectory protocol
     (apply U(x), sample a projective measurement, apply the conditional
     rotation, repeat) over many shots, build the Z-correlator features by
     shot-averaging, and confirm they converge to the exact features as
     1/sqrt(shots). This validates the whole sampling-free premise from first
     principles -- no density matrix, pure states only.
  3. Controllability  -- linearise the input-driven Markov map about x=0 and
     report the controllability spectrum; the number of well-conditioned modes
     is the integer ceiling the MC profile fills.

Usage:  python3 scripts/verify_nqubit_rc.py [N]      (default N=3)
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from optimize_nqubit_rc import ExactRC, StructuredAnsatz, diagnostics  # noqa: E402
from rydberg_qrc.train import memory_capacity  # noqa: E402


def load_reservoir(N):
    """Return (U_of_x, theta, Psi, OBS, tau_max, washout, meta) for cached best."""
    data = json.loads((REPO / 'scripts' / 'optimal_nqubit_rc_result.json').read_text())
    rec = data[f'N{N}']
    rc = ExactRC(N, tau_max=rec.get('tau_max', 15), washout=rec.get('washout', 100))
    params = np.asarray(rec['params'], dtype=float)
    if rec.get('ansatz') == 'structured':
        sa = StructuredAnsatz(N, depth=rec['depth'])
        theta = sa.unpack(params)[2]

        def U_of_x(x, sa=sa, params=params):
            U, _ = sa.U_all(params, np.array([x]))
            return U[0]
    else:
        U_of_x, theta = rc._general_U(params)
    Psi = rc.rotated_basis(theta)
    return U_of_x, theta, Psi, rc.OBS, rc, rec


def exact_features(U_of_x, Psi, OBS, x_seq):
    D = Psi.shape[0]
    p = np.full(D, 1.0 / D)
    F = np.empty((len(x_seq), OBS.shape[0]))
    for t, x in enumerate(x_seq):
        T = np.abs(U_of_x(x) @ Psi.T) ** 2
        q = T @ p
        F[t] = OBS @ q
        p = q
    return F


def mc_convergence(U_of_x, Psi, OBS, rc):
    print('1. EXACT-MC CONVERGENCE  (bound 2^N-1 =', 2 ** rc.N - 1, ')')
    print('   seq_len \\ ridge   ' + '  '.join(f'{l:>8.0e}' for l in
                                              (1e-10, 1e-8, 1e-6, 1e-4)))
    for L in (700, 2000, 5000, 10000, 20000):
        xv = np.random.default_rng(7).uniform(-1, 1, L)
        F = exact_features(U_of_x, Psi, OBS, xv)
        row = []
        for lam in (1e-10, 1e-8, 1e-6, 1e-4):
            _, tot = memory_capacity(F[rc.washout:], xv, washout=rc.washout,
                                     max_delay=rc.tau_max, lam=lam, train_frac=0.5)
            row.append(tot)
        print(f'   {L:>7d}          ' + '  '.join(f'{v:8.4f}' for v in row))


def mc_trajectory_crosscheck(U_of_x, Psi, OBS, rc, seq_len=2000):
    """Simulate the actual trajectory protocol over shots; compare to exact."""
    print('\n2. MONTE-CARLO TRAJECTORY CROSS-CHECK  (pure-state simulation)')
    D = Psi.shape[0]
    xv = np.random.default_rng(11).uniform(-1, 1, seq_len)
    # precompute per-step unitary and the column-Z-correlator lookup
    Us = [U_of_x(x) for x in xv]
    OBS_T = OBS.T                                  # (D, n_obs): feature of outcome c
    F_exact = exact_features(U_of_x, Psi, OBS, xv)
    print(f'   exact-MC features ready ({seq_len} steps).  shots -> feature RMS error:')
    rng = np.random.default_rng(2024)
    for S in (500, 2000, 8000, 32000):
        psi = np.zeros((S, D), dtype=complex)
        psi[:, 0] = 1.0                            # all shots start in |0...0>
        Fsum = np.zeros((seq_len, OBS.shape[0]))
        for t in range(seq_len):
            phi = psi @ Us[t].T                    # (S,D): apply U(x_t)
            probs = np.abs(phi) ** 2
            probs /= probs.sum(axis=1, keepdims=True)
            r = rng.random(S)
            c = (np.cumsum(probs, axis=1) < r[:, None]).sum(axis=1)
            c = np.clip(c, 0, D - 1)               # sampled outcomes
            Fsum[t] = OBS_T[c].sum(axis=0)         # sum of Z-correlators of bits
            psi = Psi[c]                           # collapse + conditional rotation
        F_mc = Fsum / S
        rms = np.sqrt(np.mean((F_mc[rc.washout:] - F_exact[rc.washout:]) ** 2))
        _, mc_mc = memory_capacity(F_mc[rc.washout:], xv, washout=rc.washout,
                                   max_delay=rc.tau_max, lam=1e-6, train_frac=0.5)
        print(f'     shots={S:>6d}   feature RMS = {rms:.5f}   MC(from shots) = {mc_mc:.4f}')
    _, mc_ex = memory_capacity(F_exact[rc.washout:], xv, washout=rc.washout,
                               max_delay=rc.tau_max, lam=1e-6, train_frac=0.5)
    print(f'     exact (oo shots)            {"":12s} MC(exact)      = {mc_ex:.4f}')


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    U_of_x, theta, Psi, OBS, rc, rec = load_reservoir(N)
    print(f'=== Verifying N={N} optimum '
          f"(ansatz={rec.get('ansatz', 'general')}, "
          f"depth={rec.get('depth', '-')}, theta={theta:.4f}) ===")
    print(f"   cached MC_total = {rec['mc_total']:.4f}   bound = {2**N - 1}\n")
    mc_convergence(U_of_x, Psi, OBS, rc)
    mc_trajectory_crosscheck(U_of_x, Psi, OBS, rc)
    if rec.get('ansatz') == 'structured':
        print('\n3. CONTROLLABILITY / SPECTRUM')
        d = diagnostics(N, rec['depth'], rec['params'], verify_len=8000)
        print(f"   ctrl effective rank = {d['ctrl_eff_rank']}  (bound {2**N - 1})")
        print(f"   ctrl SV (normalised) = {np.round(d['ctrl_sv_normalised'], 3)}")
        print(f"   T_0 |eig|            = {np.round(d['T0_spectrum'], 3)}")
        print(f"   MC long (8000)       = {d['mc_long']:.4f}")


if __name__ == '__main__':
    main()
