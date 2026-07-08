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
import os
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

# Pin BLAS to one thread per process: the matrices here are tiny (<=16x16), so
# BLAS multithreading is pure overhead, and it badly oversubscribes the cores
# when the multi-start pool runs many workers. Must precede the numpy import.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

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
        self.zvals = zvals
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

    # ---- propagation given precomputed per-step transition matrices -------
    def features_from_T(self, T_all, OBS=None):
        """Propagate the exact outcome distribution given T_all[t] = T(x_t)."""
        OBS = self.OBS if OBS is None else OBS
        p = np.full(self.DIM, 1.0 / self.DIM)
        F = np.empty((T_all.shape[0], OBS.shape[0]))
        for t in range(T_all.shape[0]):
            q = T_all[t] @ p
            F[t] = OBS @ q
            p = q
        return F


# --------------------------------------------------------------------------
# Structured brick-wall ansatz (low-dim; tractable for N >= 3)
# --------------------------------------------------------------------------
def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], dtype=complex)


def _su2(a, b, c):
    return _rz(a) @ _ry(b) @ _rz(c)


def _bkron(A, B):
    """Batched Kronecker product of (T,a,a) and (T,b,b) -> (T,ab,ab)."""
    T, a = A.shape[0], A.shape[1]
    b = B.shape[1]
    return np.einsum('tij,tkl->tikjl', A, B).reshape(T, a * b, a * b)


class StructuredAnsatz:
    """Brick-wall circuit U(x) reused for any N, with a vectorised exact-MC eval.

    ``depth`` blocks of  [SU(2) layer -> ZZ chain -> input-encoding Ry layer],
    followed by a final SU(2) layer; conditional rotation by ``theta``.  Far
    fewer parameters than the general ``V diag(e^{-ixg}) W`` form, so scipy DE
    is tractable for N = 3 (bound 7) and even N = 4 (bound 15).

        U(x) = L_out . prod_{d=depth..1} [ ENC_d(x) . ZZ_d . SU2_d ]

    where ENC_d(x) = (x) Ry(s_{d,i} x + o_{d,i}) and ZZ_d is a chain of
    exp(-i J_{d,p}/2 . Z Z) entanglers.
    """

    def __init__(self, N, depth=2, tau_max=15, washout=100, lam=1e-8,
                 train_frac=0.5):
        self.N = N
        self.D = 2 ** N
        self.depth = depth
        self.rc = ExactRC(N, tau_max=tau_max, washout=washout, lam=lam,
                          train_frac=train_frac)
        self.zvals = self.rc.zvals          # (D, N) Z eigenvalues per qubit
        self.pairs = [(i, i + 1) for i in range(N - 1)]
        self.n_su2 = 3 * N
        self.n_zz = max(0, N - 1)
        self.n_enc = 2 * N
        self.nblock = self.n_su2 + self.n_zz + self.n_enc
        self.ndim = depth * self.nblock + self.n_su2 + 1

    # ---- parameter handling ---------------------------------------------
    def bounds(self):
        b = []
        for _ in range(self.depth):
            b += [(-np.pi, np.pi)] * self.n_su2
            b += [(-np.pi, np.pi)] * self.n_zz
            b += [(-2.0, 2.0), (-np.pi, np.pi)] * self.N      # (s_i, o_i)
        b += [(-np.pi, np.pi)] * self.n_su2                   # L_out
        b += [(0.0, np.pi)]                                   # theta
        return b

    def unpack(self, p):
        idx, blocks = 0, []
        for _ in range(self.depth):
            su2 = p[idx:idx + self.n_su2]; idx += self.n_su2
            zz = p[idx:idx + self.n_zz]; idx += self.n_zz
            enc = p[idx:idx + self.n_enc]; idx += self.n_enc
            blocks.append((su2, zz, enc))
        lout = p[idx:idx + self.n_su2]; idx += self.n_su2
        theta = p[idx]
        return blocks, lout, theta

    # ---- circuit layers --------------------------------------------------
    def _su2_layer(self, ang):
        M = np.array([[1.0 + 0j]])
        for i in range(self.N):
            M = np.kron(M, _su2(ang[3 * i], ang[3 * i + 1], ang[3 * i + 2]))
        return M

    def _zz_diag(self, Js):
        ang = np.zeros(self.D)
        for p_idx, (i, j) in enumerate(self.pairs):
            ang += Js[p_idx] * self.zvals[:, i] * self.zvals[:, j]
        return np.exp(-0.5j * ang)          # diagonal vector (length D)

    def _enc_layer(self, enc, x_seq):
        """Batched encoding layer ENC(x): (T, D, D)."""
        T = len(x_seq)
        M = np.broadcast_to(np.eye(1, dtype=complex), (T, 1, 1))
        for i in range(self.N):
            s, o = enc[2 * i], enc[2 * i + 1]
            ang = s * x_seq + o                      # (T,)
            c, sn = np.cos(ang / 2), np.sin(ang / 2)
            g = np.empty((T, 2, 2), dtype=complex)
            g[:, 0, 0] = c; g[:, 0, 1] = -sn
            g[:, 1, 0] = sn; g[:, 1, 1] = c
            M = _bkron(M, g)
        return M

    # ---- U(x) for all x, vectorised -------------------------------------
    def U_all(self, p, x_seq):
        blocks, lout_p, theta = self.unpack(p)
        Lout = self._su2_layer(lout_p)
        acc = None
        for d in range(self.depth):
            su2_p, zz_p, enc_p = blocks[d]
            S_d = self._zz_diag(zz_p)[:, None] * self._su2_layer(su2_p)   # (D,D)
            ENC_d = self._enc_layer(enc_p, x_seq)                         # (T,D,D)
            step = ENC_d @ S_d
            acc = step if acc is None else step @ acc
        U = Lout @ acc                                                    # (T,D,D)
        return U, theta

    def T_all(self, p, x_seq):
        U, theta = self.U_all(p, x_seq)
        Psi = self.rc.rotated_basis(theta)
        return np.abs(U @ Psi.T) ** 2, theta            # (T,D,D), column-stochastic

    # ---- exact MC --------------------------------------------------------
    def features(self, p, x_seq):
        T, _ = self.T_all(p, x_seq)
        return self.rc.features_from_T(T)

    def mc(self, p, x_seq, max_delay=None, lam=None, train_frac=None):
        F = self.features(p, x_seq)
        rc = self.rc
        mcs, tot = memory_capacity(
            F[rc.washout:], x_seq, washout=rc.washout,
            max_delay=rc.tau_max if max_delay is None else max_delay,
            lam=rc.lam if lam is None else lam,
            train_frac=rc.train_frac if train_frac is None else train_frac)
        return tot, mcs

    def neg_mc(self, p, x_seq):
        return -self.mc(p, x_seq)[0]


# --------------------------------------------------------------------------
# Optimisation
# --------------------------------------------------------------------------
def fresh_mc(rc, params, seeds=(101, 102, 103), length=20000):
    """Selection-bias-free MC: re-evaluate on freshly seeded input sequences.

    The DE search selects directly on the held-out-tail MC of the single search
    sequence, so the selected optimum is inflated and can exceed the proven
    bound 2^N - 1 (e.g. selected 1.06 for N=1, 3.08 for N=2 vs fresh ~1.00 and
    ~2.97 at this default length). Fresh, longer sequences remove the selection
    bias and shrink the r^2 estimator's positive small-sample bias (~n_delays /
    n_test). Returns (mean_total, per_seed_totals, mc_tau_first_seed).
    """
    tots, mcs0 = [], None
    for s in seeds:
        xf = np.random.default_rng(s).uniform(-1, 1, length)
        tot, mcs = rc.mc(params, xf)
        tots.append(float(tot))
        if mcs0 is None:
            mcs0 = mcs
    return float(np.mean(tots)), tots, mcs0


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
    # ``tot`` is a model-selection value (DE optimized this exact number on this
    # exact sequence) and may exceed the bound; store the honest fresh-input
    # re-evaluation alongside it.
    fresh_mean, fresh_all, fresh_tau = fresh_mc(rc, res.x)
    if verbose:
        bound = 2 ** N - 1
        prof = '  '.join(f'{mcs[k]:.3f}' for k in range(min(8, tau_max + 1)))
        print(f'N={N}: MC_total = {tot:.4f} (selection-biased; bound 2^N-1 = '
              f'{bound}),  {rc.ndim} params, {time.time() - t0:.0f}s, '
              f'{res.nfev} evals')
        print(f'      fresh-input MC = {fresh_mean:.4f}  (seeds {fresh_all})')
        print(f'      MC_tau[0:8] = {prof}')
    return dict(N=N, params=res.x.tolist(), mc_total=float(tot),
                selection_biased=True,          # mc_total/mc_tau: see fresh_mc
                mc_total_fresh=fresh_mean, mc_total_fresh_per_seed=fresh_all,
                mc_tau_fresh=fresh_tau.tolist(),
                mc_tau=mcs.tolist(), n_params=rc.ndim, x_seq_len=len(x_seq),
                tau_max=tau_max, washout=washout)


# --------------------------------------------------------------------------
# Structured multi-start search (parallel across cores)
# --------------------------------------------------------------------------
def _struct_worker(cfg):
    """Top-level worker (picklable) running one structured-ansatz DE restart.

    ``cfg['lam']`` is the TRAINING ridge used in the optimization objective.
    A larger lam suppresses high-weight weak-mode readouts, so the optimizer
    favours well-conditioned (finite-shot-robust) memory at some cost in the
    lambda->0 exact MC.
    """
    sa = StructuredAnsatz(cfg['N'], depth=cfg['depth'], tau_max=cfg['tau_max'],
                          washout=cfg['washout'], lam=cfg.get('lam', 1e-8))
    x_seq = cfg['x_seq']
    res = differential_evolution(
        sa.neg_mc, sa.bounds(), args=(x_seq,), maxiter=cfg['maxiter'],
        popsize=cfg['popsize'], tol=1e-9, seed=cfg['seed'], polish=True,
        mutation=(0.3, 1.3), recombination=0.85)
    tot, mcs = sa.mc(res.x, x_seq)
    return dict(N=cfg['N'], depth=cfg['depth'], seed=cfg['seed'], ndim=sa.ndim,
                lam=cfg.get('lam', 1e-8), params=res.x.tolist(),
                mc_total=float(tot), mc_tau=mcs.tolist(), nfev=int(res.nfev))


def optimize_structured(N, depths=(2,), seeds=(1, 2, 3, 4), x_seq=None,
                        tau_max=15, washout=100, maxiter=150, popsize=20,
                        n_workers=None, verbose=True, lam=1e-8):
    """Parallel multi-start over (depth, seed); return (best, all_runs).

    ``lam`` is the training ridge in the optimization objective (default 1e-8
    targets exact MC; larger values target finite-shot-robust MC).
    """
    if x_seq is None:
        x_seq = np.random.default_rng(0).uniform(-1, 1, 700)
    cfgs = [dict(N=N, depth=d, seed=s, maxiter=maxiter, popsize=popsize,
                 tau_max=tau_max, washout=washout, x_seq=x_seq, lam=lam)
            for d in depths for s in seeds]
    n_workers = min(len(cfgs), max(1, (os.cpu_count() or 2) - 1)) \
        if n_workers is None else n_workers
    t0 = time.time()
    with Pool(n_workers) as pool:
        runs = pool.map(_struct_worker, cfgs)
    runs.sort(key=lambda r: -r['mc_total'])
    best = runs[0]
    if verbose:
        print(f'\nN={N} structured multi-start: {len(cfgs)} restarts on '
              f'{n_workers} workers, {time.time() - t0:.0f}s')
        for r in runs:
            print(f"  depth={r['depth']} seed={r['seed']}  "
                  f"MC={r['mc_total']:.4f}  ({r['nfev']} evals)")
        prof = '  '.join(f'{v:.3f}' for v in best['mc_tau'][:8])
        print(f"BEST: depth={best['depth']} seed={best['seed']}  "
              f"MC={best['mc_total']:.4f}  (bound 2^N-1 = {2**N - 1})")
        print(f'      MC_tau[0:8] = {prof}')
    return best, runs


def diagnostics(N, depth, params, x_seq=None, verify_len=5000):
    """T_0 spectrum, controllability-Gramian SVs, and short/long-sequence MC."""
    sa = StructuredAnsatz(N, depth=depth)
    params = np.asarray(params, dtype=float)
    if x_seq is None:
        x_seq = np.random.default_rng(0).uniform(-1, 1, 700)
    D = sa.D
    eps = 1e-4
    grid = np.array([0.0, eps, -eps])
    Tg, _ = sa.T_all(params, grid)
    T0, dTdx = Tg[0], (Tg[1] - Tg[2]) / (2 * eps)
    ev = np.sort(np.abs(np.linalg.eigvals(T0)))[::-1]
    w, Vv = np.linalg.eig(T0)
    k = int(np.argmin(np.abs(w - 1.0)))
    qstar = np.real(Vv[:, k]); qstar = qstar / qstar.sum()
    b = dTdx @ qstar
    C = np.empty((D, D)); v = b.copy()
    for j in range(D):
        C[:, j] = v; v = T0 @ v
    sv = np.linalg.svd(C, compute_uv=False)
    sv_n = (sv / sv[0]).tolist() if sv[0] > 0 else sv.tolist()
    eff_rank = int((sv > 1e-3 * sv[0]).sum()) if sv[0] > 0 else 0
    xv = np.random.default_rng(123).uniform(-1, 1, verify_len)
    tot_long, mcs_long = sa.mc(params, xv, lam=1e-8)
    tot_short, _ = sa.mc(params, x_seq, lam=1e-8)
    return dict(T0_spectrum=ev.tolist(), ctrl_sv_normalised=sv_n,
                ctrl_eff_rank=eff_rank, mc_short=float(tot_short),
                mc_long=float(tot_long), mc_tau_long=mcs_long.tolist())


def _merge_json(key, payload):
    out = REPO / 'scripts' / 'optimal_nqubit_rc_result.json'
    data = json.loads(out.read_text()) if out.exists() else {}
    data[key] = payload
    out.write_text(json.dumps(data, indent=2))
    print(f'\nmerged {key} into {out}')


def run_structured(N, depths, seeds, maxiter, popsize, verify_len=5000):
    x_seq = np.random.default_rng(0).uniform(-1, 1, 700)
    best, runs = optimize_structured(N, depths=depths, seeds=seeds, x_seq=x_seq,
                                     maxiter=maxiter, popsize=popsize)
    diag = diagnostics(N, best['depth'], best['params'], x_seq=x_seq,
                       verify_len=verify_len)
    print(f"  verify: MC_short={diag['mc_short']:.4f}  "
          f"MC_long={diag['mc_long']:.4f}  ctrl_eff_rank={diag['ctrl_eff_rank']}"
          f"  (bound {2**N - 1})")
    print(f"  T_0 |eig| = {np.round(diag['T0_spectrum'], 3)}")
    # keep only the summary per restart (drop the bulky per-run params arrays;
    # the winning params are stored at the top level via dict(best, ...))
    runs_slim = [{k: v for k, v in r.items() if k != 'params'} for r in runs]
    # 'mc_total' is the multi-start selection value on the search sequence
    # (selection-biased); 'mc_total_fresh' (= diagnostics mc_long, fresh seed,
    # length verify_len) is the honest held-out re-evaluation.
    payload = dict(best, bound=2 ** N - 1, all_runs=runs_slim, diagnostics=diag,
                   x_seq_len=len(x_seq), ansatz='structured',
                   selection_biased=True, mc_total_fresh=diag['mc_long'],
                   tau_max=15, washout=100)
    _merge_json(f'N{N}', payload)
    return payload


def main():
    rng = np.random.default_rng(0)
    x_seq = rng.uniform(-1, 1, 700)
    results = {}
    for N in (1, 2):
        results[f'N{N}'] = optimize(N, x_seq=x_seq, seed=1)
    out = REPO / 'scripts' / 'optimal_nqubit_rc_result.json'
    data = json.loads(out.read_text()) if out.exists() else {}
    data.update(results)
    out.write_text(json.dumps(data, indent=2))
    print(f'\nwrote {out}')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if cmd == 'n3':
        # the L-BFGS-B polish does most of the work, so a light DE + several
        # restarts reaches the bound far faster than a single deep DE.
        run_structured(3, depths=(2, 3), seeds=(1, 2, 3, 4),
                       maxiter=20, popsize=12, verify_len=8000)
    elif cmd == 'n4':
        run_structured(4, depths=(2, 3), seeds=(1, 2, 3, 4),
                       maxiter=30, popsize=12, verify_len=8000)
    else:
        main()
