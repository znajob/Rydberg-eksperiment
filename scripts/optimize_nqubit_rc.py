"""Optimal memory capacity of an N-qubit reservoir computer under the fixed
trajectory protocol  U(x) -> projective measurement -> conditional rotation.

This is a self-contained sub-project. The central observation is that the
protocol makes the *shot-averaged* reservoir state an explicit, low-dimensional
classical object, so the memory capacity (MC) can be computed EXACTLY (no Monte
Carlo) and optimized over the encoding unitary U(x) and the rotation angle theta.

Exact-MC machinery
------------------
Measure-every-step + a fixed conditional rotation means that, after each
measurement, the reservoir is a classical mixture over the 2**N fixed pure
states ``|psi_b>`` (the rotated image of basis state ``b``). Writing the mixture
weights as a probability vector ``p`` over the 2**N outcomes, one step is

    q_t = T(x_t) p_{t-1},   p_t = q_t,
    T(x)[c, b] = | <c| U(x) |psi_b> |^2     (column-stochastic),

and every Pauli-Z observable is a *linear* functional of ``q``. So the reservoir
is a (2**N - 1)-dimensional input-driven linear-readout system, and:

  * MC is deterministic (propagate the 2**N vector, ridge-fit the readout);
  * by Jaeger's theorem the total linear MC is bounded by the reservoir-state
    dimension, **MC_total <= 2**N - 1**, and the bound is tight.

U(x) parameterisation
---------------------
General single-scalar-input unitary  U(x) = V . diag(e^{-i x g}) . W , with
V, W in U(2**N) (each from a Hermitian generator) and g in R^{2**N}. The
conditional rotation sends a qubit measured ``|1>`` to
``i sin(theta/2)|0> + cos(theta/2)|1>`` (the R_X form of Ricci/Monzani Eq. 6).

Run ``python3 scripts/optimize_nqubit_rc.py`` to reproduce the N=1 (MC->1) and
N=2 (MC->3) optima and write them to ``scripts/optimal_nqubit_rc_result.json``.
"""
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import differential_evolution

REPO = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(REPO))
from rydberg_qrc.train import memory_capacity, ridge_fit, predict  # noqa: E402


# --------------------------------------------------------------------------
# Exact-MC reservoir machinery
# --------------------------------------------------------------------------
class ExactRC:
    """Exact (sampling-free) memory capacity for the U(x)+measure+rotate protocol.

    Reads out the full set of Pauli-Z correlators (bias, <Z_i>, <Z_iZ_j>, ...),
    which is an invertible linear map of the 2**N outcome distribution, so the
    readout accesses the entire reservoir state.
    """

    def __init__(self, N, tau_max=15, washout=100, lam=1e-8, train_frac=0.5,
                 max_order=None):
        self.N = N
        self.DIM = 2 ** N
        self.tau_max = tau_max
        self.washout = washout
        self.lam = lam
        self.train_frac = train_frac
        shifts = np.arange(N - 1, -1, -1)
        self.bits = np.stack([((np.arange(self.DIM) >> s) & 1) for s in shifts], axis=1)
        zvals = 1.0 - 2.0 * self.bits          # Z eigenvalue per qubit per basis state
        # observable matrix: rows are bias + all Z-correlators up to max_order
        max_order = N if max_order is None else max_order
        rows = [np.ones(self.DIM)]
        for r in range(1, max_order + 1):
            for S in combinations(range(N), r):
                prod = np.ones(self.DIM)
                for q in S:
                    prod = prod * zvals[:, q]
                rows.append(prod)
        self.OBS = np.stack(rows, axis=0)      # (n_obs, DIM)
        # parameter layout for the general U(x) = V diag(e^{-i x g}) W
        self.nherm = self.DIM * self.DIM
        self.ndim = 2 * self.nherm + self.DIM + 1   # v, w, g, theta

    # ---- building blocks -------------------------------------------------
    def _herm(self, p):
        H = np.zeros((self.DIM, self.DIM), dtype=complex)
        np.fill_diagonal(H, p[:self.DIM])
        off = p[self.DIM:]
        k = 0
        for a in range(self.DIM):
            for b in range(a + 1, self.DIM):
                H[a, b] = off[k] + 1j * off[k + 1]
                H[b, a] = np.conj(H[a, b])
                k += 2
        return H

    def rotated_basis(self, theta):
        """Rows: pure state |psi_b> the reservoir is prepared in after measuring b."""
        s, c = np.sin(theta / 2), np.cos(theta / 2)
        Psi = np.zeros((self.DIM, self.DIM), dtype=complex)
        for b in range(self.DIM):
            psi = np.array([1.0 + 0j])
            for q in range(self.N):
                amp = (np.array([1.0, 0.0], dtype=complex) if self.bits[b, q] == 0
                       else np.array([1j * s, c]))
                psi = np.kron(psi, amp)
            Psi[b] = psi
        return Psi

    def split(self, params):
        vp = params[:self.nherm]
        wp = params[self.nherm:2 * self.nherm]
        g = params[2 * self.nherm:2 * self.nherm + self.DIM]
        theta = params[-1]
        return vp, wp, g, theta

    def U_of_x_factory(self, params):
        """Return a function x -> U(x) for the general parameterisation."""
        vp, wp, g, theta = self.split(params)
        V = expm(1j * self._herm(vp))
        W = expm(1j * self._herm(wp))
        return lambda x: V @ (np.exp(-1j * x * g)[:, None] * W), theta, V, W, g

    # ---- exact features & MC --------------------------------------------
    def features(self, U_of_x, theta, x_seq):
        """Propagate the exact outcome distribution; return (T, n_obs) features.

        ``U_of_x`` may be either a callable x -> U(x), or a precomputed
        ``V @ (phase * W)`` factory; here we accept a callable returning U(x).
        """
        Psi = self.rotated_basis(theta)
        p = np.full(self.DIM, 1.0 / self.DIM)
        F = np.empty((len(x_seq), self.OBS.shape[0]))
        for t, x in enumerate(x_seq):
            Ux = U_of_x(x)
            T = np.abs(Ux @ Psi.T) ** 2          # T[c,b] = |<c|U(x)|psi_b>|^2
            q = T @ p
            F[t] = self.OBS @ q
            p = q
        return F

    def mc(self, params, x_seq):
        U_of_x, theta = self._general_U(params)
        F = self.features(U_of_x, theta, x_seq)
        mcs, tot = memory_capacity(F[self.washout:], x_seq, washout=self.washout,
                                   max_delay=self.tau_max, lam=self.lam,
                                   train_frac=self.train_frac)
        return tot, mcs

    def _general_U(self, params):
        vp, wp, g, theta = self.split(params)
        V = expm(1j * self._herm(vp))
        W = expm(1j * self._herm(wp))
        WP = W                                   # closure captures matrices
        return (lambda x, V=V, W=W, g=g: V @ (np.exp(-1j * x * g)[:, None] * W)), theta

    def neg_mc(self, params, x_seq):
        return -self.mc(params, x_seq)[0]


# --------------------------------------------------------------------------
# Optimisation
# --------------------------------------------------------------------------
def optimize(N, x_seq=None, tau_max=15, washout=100, seed=1, maxiter=150,
             popsize=20, verbose=True):
    rc = ExactRC(N, tau_max=tau_max, washout=washout)
    if x_seq is None:
        x_seq = np.random.default_rng(0).uniform(-1, 1, 700)
    bounds = [(-np.pi, np.pi)] * (rc.ndim - 1) + [(0.0, np.pi)]
    t0 = time.time()
    res = differential_evolution(
        rc.neg_mc, bounds, args=(x_seq,), maxiter=maxiter, popsize=popsize,
        tol=1e-8, seed=seed, polish=True, mutation=(0.3, 1.3), recombination=0.85)
    tot, mcs = rc.mc(res.x, x_seq)
    if verbose:
        bound = 2 ** N - 1
        prof = '  '.join(f'{mcs[k]:.3f}' for k in range(min(8, tau_max + 1)))
        print(f'N={N}: MC_total = {tot:.4f}  (bound 2^N-1 = {bound}),  '
              f'{rc.ndim} params, {time.time() - t0:.0f}s, {res.nfev} evals')
        print(f'      MC_tau[0:8] = {prof}')
    return dict(N=N, params=res.x.tolist(), mc_total=float(tot),
                mc_tau=mcs.tolist(), n_params=rc.ndim, x_seq_len=len(x_seq),
                tau_max=tau_max, washout=washout)


def main():
    rng = np.random.default_rng(0)
    x_seq = rng.uniform(-1, 1, 700)
    results = {}
    for N in (1, 2):
        results[f'N{N}'] = optimize(N, x_seq=x_seq, seed=1)
    out = REPO / 'scripts' / 'optimal_nqubit_rc_result.json'
    out.write_text(json.dumps(results, indent=2))
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
