"""Improve the memory capacity of the *global-control* Rydberg reservoir by
transferring the construction principles from the optimal-N-qubit RC study.

Principle (from scripts/optimize_nqubit_rc.py + the MC<=2^N-1 proof): the exact-MC
ceiling is reached only when the input excites MANY controllable modes of the
measure+rotate transition matrix T(x). A single GLOBAL Rydberg quench
U(x) = exp(-i tau H(delta0 + s x)) couples the input through the *symmetric*
operator sum_i n_i (dH/ddelta = -sum_i n_i), so it drives ~1 mode and caps at
MC ~ 0.1 (see memory note rydberg-mc-horizon-limit). We break that symmetry:

  global   : delta_j = o + g x        (one offset, one gain; symmetric coupling)
  disorder : delta_j = o_j + g x      (static per-site offsets; asymmetric H)
  persite  : delta_j = o_j + g_j x    (per-site input gains == per-qubit encoding)

All three use the rotate channel (the conditional rotation is the other resource:
it sets the mode leak rates). Because measure-every-step + rotate makes the
shot-averaged state the same classical 2^N-simplex, the exact (sampling-free) MC
machinery of ExactRC applies verbatim with U(x) = the Rydberg quench.

Usage:  python3 scripts/rydberg_mc_optimize.py explore   (quick sanity)
        python3 scripts/rydberg_mc_optimize.py optimize  (full DE search)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rydberg_qrc.hamiltonian import RydbergHamiltonian  # noqa: E402
from optimize_nqubit_rc import ExactRC  # noqa: E402
from rydberg_qrc.train import memory_capacity  # noqa: E402
from rydberg_qrc.tasks import narma, narma_input  # noqa: E402


class RydbergExactMC:
    """Exact (sampling-free) MC for a global-control Rydberg reservoir in the
    measure-every-step + conditional-rotation (rotate) regime."""

    def __init__(self, n=2, m=2, C6=4.0, a=1.0, b=1.0, tau_max=15, washout=100):
        self.H = RydbergHamiltonian(n, m, a, b, C6, sparse=False)
        self.N = n * m
        self.DIM = 2 ** self.N
        self.n_op = [np.asarray(o, dtype=complex) for o in self.H.n_op]
        self.sum_sx = np.asarray(self.H._sum_sx, dtype=complex)
        self.H_int = np.asarray(self.H._H_int, dtype=complex)
        self.rc = ExactRC(self.N, tau_max=tau_max, washout=washout)
        self.tau_max, self.washout = tau_max, washout

    def U_all(self, omega, tau, offsets, gains, x_seq):
        """Batched U(x_t) = exp(-i tau H(x_t)) for the whole sequence.

        H(x) = (omega/2) sum sx - sum_j (offsets[j] + gains[j] x) n_j + H_int.
        """
        offsets = np.broadcast_to(offsets, (self.N,))
        gains = np.broadcast_to(gains, (self.N,))
        n_base = sum(offsets[j] * self.n_op[j] for j in range(self.N))
        n_in = sum(gains[j] * self.n_op[j] for j in range(self.N))
        H_base = 0.5 * omega * self.sum_sx + self.H_int - n_base
        H_in = -n_in                                            # coefficient of x
        x = np.asarray(x_seq)
        H_all = H_base[None] + x[:, None, None] * H_in[None]     # (T, D, D)
        w, V = np.linalg.eigh(H_all)                            # batched
        phase = np.exp(-1j * tau * w)                           # (T, D)
        Vh = np.conjugate(np.transpose(V, (0, 2, 1)))
        U_all = (V * phase[:, None, :]) @ Vh                    # V diag(phase) V^dag
        return U_all

    def mc(self, theta, omega, tau, offsets, gains, x_seq, lam=1e-8):
        U_all = self.U_all(omega, tau, offsets, gains, x_seq)
        Psi = self.rc.rotated_basis(theta)
        T_all = np.abs(U_all @ Psi.T) ** 2                      # (T, D, D)
        F = self.rc.features_from_T(T_all)
        mcs, tot = memory_capacity(F[self.washout:], x_seq, washout=self.washout,
                                   max_delay=self.tau_max, lam=lam, train_frac=0.5)
        return tot, mcs


def explore():
    rng = np.random.default_rng(0)
    x_seq = rng.uniform(-1, 1, 600)
    for (n, m, C6) in [(2, 2, 4.0), (2, 3, 4.0)]:
        r = RydbergExactMC(n, m, C6=C6)
        N = r.N
        print(f'\n=== {n}x{m} Rydberg (N={N}, bound 2^N-1={2**N-1}, C6={C6}) ===')
        best = {}
        for theta in (0.4, 0.8, 1.2, 1.6):
            for omega in (1.0, 2.0):
                for tau in (1.0, 2.0, 3.0):
                    # global symmetric
                    g = r.mc(theta, omega, tau, np.zeros(N), np.ones(N), x_seq)[0]
                    best['global'] = max(best.get('global', 0), g)
                    # static disorder (fixed pattern), uniform input gain
                    off = rng.uniform(-1.5, 1.5, N)
                    d = r.mc(theta, omega, tau, off, np.ones(N), x_seq)[0]
                    best['disorder'] = max(best.get('disorder', 0), d)
                    # per-site input gains
                    gv = rng.uniform(0.3, 1.7, N)
                    p = r.mc(theta, omega, tau, off, gv, x_seq)[0]
                    best['persite'] = max(best.get('persite', 0), p)
        for k in ('global', 'disorder', 'persite'):
            print(f'  best {k:9s} MC = {best[k]:.3f}')


# ----- full DE optimization per coupling mode -----------------------------
def _ryd_worker(cfg):
    r = RydbergExactMC(cfg['n'], cfg['m'], C6=cfg['C6'],
                       tau_max=cfg['tau_max'], washout=cfg['washout'])
    N = r.N
    x_seq = cfg['x_seq']
    mode = cfg['mode']

    def unpack(p):
        theta, omega, tau = p[0], p[1], p[2]
        if mode == 'global':
            offsets = np.full(N, p[3]); gains = np.full(N, p[4])
        elif mode == 'disorder':
            offsets = p[3:3 + N]; gains = np.full(N, p[3 + N])
        else:  # persite
            offsets = p[3:3 + N]; gains = p[3 + N:3 + 2 * N]
        return theta, omega, tau, offsets, gains

    def neg_mc(p):
        theta, omega, tau, offsets, gains = unpack(p)
        return -r.mc(theta, omega, tau, offsets, gains, x_seq, lam=cfg['lam'])[0]

    if mode == 'global':
        bounds = [(0, np.pi), (0.2, 3.0), (0.3, 4.0), (-2, 2), (0.1, 3)]
    elif mode == 'disorder':
        bounds = [(0, np.pi), (0.2, 3.0), (0.3, 4.0)] + [(-2.5, 2.5)] * N + [(0.1, 3)]
    else:
        bounds = [(0, np.pi), (0.2, 3.0), (0.3, 4.0)] + [(-2.5, 2.5)] * N + [(-2.5, 2.5)] * N
    res = differential_evolution(neg_mc, bounds, maxiter=cfg['maxiter'],
                                 popsize=cfg['popsize'], tol=1e-9, seed=cfg['seed'],
                                 polish=True, mutation=(0.3, 1.3), recombination=0.85)
    theta, omega, tau, offsets, gains = unpack(res.x)
    tot, mcs = r.mc(theta, omega, tau, offsets, gains, x_seq, lam=cfg['lam'])
    return dict(mode=mode, seed=cfg['seed'], n=cfg['n'], m=cfg['m'], N=N,
                mc_total=float(tot), mc_tau=mcs.tolist(),
                theta=float(theta), omega=float(omega), tau=float(tau),
                offsets=np.asarray(offsets).tolist(), gains=np.asarray(gains).tolist())


# --------------------------------------------------------------------------
# NARMA benchmark (nonlinear) on the same measure-and-rotate reservoir
# --------------------------------------------------------------------------
def _unpack_mode(p, mode, N):
    theta, omega, tau = p[0], p[1], p[2]
    if mode == 'global':
        offsets = np.full(N, p[3]); gains = np.full(N, p[4])
    elif mode == 'disorder':
        offsets = p[3:3 + N]; gains = np.full(N, p[3 + N])
    else:
        offsets = p[3:3 + N]; gains = p[3 + N:3 + 2 * N]
    return theta, omega, tau, offsets, gains


def _bounds_mode(mode, N):
    if mode == 'global':
        return [(0, np.pi), (0.2, 3.0), (0.3, 4.0), (-2, 2), (0.1, 3)]
    if mode == 'disorder':
        return [(0, np.pi), (0.2, 3.0), (0.3, 4.0)] + [(-2.5, 2.5)] * N + [(0.1, 3)]
    return [(0, np.pi), (0.2, 3.0), (0.3, 4.0)] + [(-2.5, 2.5)] * (2 * N)


def _ryd_features(r, theta, omega, tau, offsets, gains, x):
    U = r.U_all(omega, tau, offsets, gains, x)
    return r.rc.features_from_T(np.abs(U @ r.rc.rotated_basis(theta).T) ** 2)


def _nmse(F, y, washout, lam=1e-6, train_frac=0.5):
    F = F[washout:]; y = np.asarray(y, float)[washout:]
    X = np.column_stack([np.ones(len(F)), F])
    ntr = int(len(X) * train_frac)
    A = X[:ntr].T @ X[:ntr] + lam * np.eye(X.shape[1])
    w = np.linalg.solve(A, X[:ntr].T @ y[:ntr])
    pred = X[ntr:] @ w
    return float(np.mean((pred - y[ntr:]) ** 2) / np.var(y[ntr:]))


def _narma_worker(cfg):
    r = RydbergExactMC(cfg['n'], cfg['m'], C6=cfg['C6'], washout=cfg['washout'])
    N, mode, order = r.N, cfg['mode'], cfg['order']
    u, y = cfg['u'], cfg['y']

    def obj(p):
        th, om, ta, off, g = _unpack_mode(p, mode, N)
        return _nmse(_ryd_features(r, th, om, ta, off, g, u), y, cfg['washout'])

    res = differential_evolution(obj, _bounds_mode(mode, N), maxiter=cfg['maxiter'],
                                 popsize=cfg['popsize'], tol=1e-9, seed=cfg['seed'],
                                 polish=True, mutation=(0.3, 1.3), recombination=0.85)
    th, om, ta, off, g = _unpack_mode(res.x, mode, N)
    # NOTE: this is the model-selection metric (held-out tail of the ONE fixed
    # input the DE optimized on), NOT a test result; see _fresh_narma_nmse.
    nmse = _nmse(_ryd_features(r, th, om, ta, off, g, u), y, cfg['washout'])
    return dict(mode=mode, order=order, seed=cfg['seed'], nmse=float(nmse),
                theta=float(th), omega=float(om), tau=float(ta),
                offsets=np.asarray(off).tolist(), gains=np.asarray(g).tolist())


def _fresh_narma_nmse(r, b, order, washout, seeds=(101, 102, 103, 104, 105),
                      length=800):
    """Selection-bias-free NMSE of a selected configuration.

    The DE search (and the per-(order, mode) selection across restarts) directly
    minimises the held-out-tail NMSE of a SINGLE fixed deterministic input
    realization (``narma_input``), so the selected value is a strongly
    optimistic idealized ceiling (a configuration selected at ~7e-4 re-evaluates
    near 0.46 here). This re-evaluates the selected reservoir controls on
    freshly seeded random inputs uniform in the same [0, 0.2] range, retraining
    only the linear readout per realization. Exact features -> cheap.
    """
    out = []
    for s in seeds:
        u = np.random.default_rng(s).uniform(0.0, 0.2, length)
        y = narma(u, order=order)
        F = _ryd_features(r, b['theta'], b['omega'], b['tau'],
                          np.asarray(b['offsets']), np.asarray(b['gains']), u)
        out.append(_nmse(F, y, washout))
    return out


def narma_optimize(n=2, m=2, C6=4.0, orders=(2, 10), seeds=(1, 2, 3),
                   maxiter=25, popsize=12, washout=100):
    """Optimize the reservoir controls for NARMA-p per input-coupling mode.

    The DE objective is the held-out-tail NMSE on one fixed quasi-periodic
    input, so that number is a model-selection metric. After selection, each
    winning configuration is re-evaluated on freshly seeded random inputs
    (_fresh_narma_nmse) and BOTH numbers are stored in the result JSON as
    ``selected_nmse`` (optimistic) and ``fresh_input_nmse`` (honest).
    """
    u = narma_input(800)                                  # Ricci quasi-periodic input
    cfgs = [dict(n=n, m=m, C6=C6, mode=mo, order=od, seed=s, maxiter=maxiter,
                 popsize=popsize, washout=washout, u=u, y=narma(u, order=od))
            for od in orders for mo in ('global', 'disorder', 'persite') for s in seeds]
    nw = min(len(cfgs), max(1, (os.cpu_count() or 2) - 1))
    print(f'NARMA optimize {n}x{m}: {len(cfgs)} runs on {nw} workers ...')
    t0 = time.time()
    with Pool(nw) as pool:
        runs = pool.map(_narma_worker, cfgs)
    print(f'  done in {time.time() - t0:.0f}s')
    best = {}
    for rr in runs:
        key = (rr['order'], rr['mode'])
        if key not in best or rr['nmse'] < best[key]['nmse']:
            best[key] = rr
    # Honest reporting: re-evaluate every selected configuration on freshly
    # seeded random inputs and store both numbers (see _fresh_narma_nmse).
    r_eval = RydbergExactMC(n, m, C6=C6, washout=washout)
    rows = []
    for od in orders:
        print(f'NARMA-{od} NMSE  [selected = on the fixed search input; '
              f'fresh = new random inputs]:')
        for mo in ('global', 'disorder', 'persite'):
            b = best[(od, mo)]
            fresh = _fresh_narma_nmse(r_eval, b, od, washout)
            b['selected_nmse'] = b.pop('nmse')     # model-selection metric
            b['fresh_input_nmse'] = float(np.mean(fresh))
            b['fresh_input_nmse_per_seed'] = [float(v) for v in fresh]
            rows.append(dict(order=od, mode=mo,
                             selected_nmse=b['selected_nmse'],
                             fresh_input_nmse=b['fresh_input_nmse']))
            print(f'  {mo:9s}: selected = {b["selected_nmse"]:.2e}   '
                  f'fresh = {b["fresh_input_nmse"]:.3f}')
    out = REPO / 'scripts' / 'rydberg_narma_result.json'
    out.write_text(json.dumps(dict(n=n, m=m, C6=C6, orders=list(orders),
                                   rows=rows, best={f'{k[0]}_{k[1]}': v
                                   for k, v in best.items()}), indent=2))
    print(f'wrote {out}')


def optimize(n=2, m=2, C6=4.0, seeds=(1, 2, 3), maxiter=40, popsize=15,
             lam=1e-8, tau_max=15, washout=100,
             out_name='rydberg_mc_result.json', seq_len=600):
    x_seq = np.random.default_rng(0).uniform(-1, 1, seq_len)
    cfgs = [dict(n=n, m=m, C6=C6, mode=mode, seed=s, maxiter=maxiter,
                 popsize=popsize, lam=lam, tau_max=tau_max, washout=washout,
                 x_seq=x_seq)
            for mode in ('global', 'disorder', 'persite') for s in seeds]
    nw = min(len(cfgs), max(1, (os.cpu_count() or 2) - 1))
    print(f'optimizing {n}x{m} Rydberg: {len(cfgs)} runs on {nw} workers ...')
    t0 = time.time()
    with Pool(nw) as pool:
        runs = pool.map(_ryd_worker, cfgs)
    print(f'  done in {time.time() - t0:.0f}s')
    best = {}
    for r in runs:
        mo = r['mode']
        if mo not in best or r['mc_total'] > best[mo]['mc_total']:
            best[mo] = r
    for mo in ('global', 'disorder', 'persite'):
        b = best[mo]
        prof = '  '.join(f'{v:.3f}' for v in b['mc_tau'][:6])
        print(f"  {mo:9s}: MC = {b['mc_total']:.3f}   (theta={b['theta']:.2f} "
              f"omega={b['omega']:.2f} tau={b['tau']:.2f})   MC_tau[0:6]={prof}")
    out = REPO / 'scripts' / out_name
    runs_slim = [dict(mode=r['mode'], seed=r['seed'], mc_total=r['mc_total'])
                 for r in runs]                       # drop bulky per-run arrays
    payload = dict(n=n, m=m, C6=C6, bound=2 ** (n * m) - 1, lam=lam,
                   best=best, all_runs=runs_slim)
    out.write_text(json.dumps(payload, indent=2))
    print(f'wrote {out}')
    return best


def verify(n=2, m=2, C6=4.0):
    """Validate the exact-MC evaluator against a from-scratch trajectory sim, and
    measure the finite-shot MC -- to test whether the old MC~0.1 was finite-shot."""
    r = RydbergExactMC(n, m, C6=C6)
    N, D = r.N, r.DIM
    rng = np.random.default_rng(0)
    x_seq = rng.uniform(-1, 1, 1500)
    configs = {
        'global':   (0.8, 2.0, 2.0, np.zeros(N), np.ones(N)),
        'disorder': (0.8, 2.0, 2.0, rng.uniform(-1.5, 1.5, N), np.ones(N)),
    }
    for name, (theta, omega, tau, off, gv) in configs.items():
        U_all = r.U_all(omega, tau, off, gv, x_seq)
        Psi = r.rc.rotated_basis(theta); OBS = r.rc.OBS; OBST = OBS.T
        F_ex = r.rc.features_from_T(np.abs(U_all @ Psi.T) ** 2)
        _, mc_ex = memory_capacity(F_ex[r.washout:], x_seq, washout=r.washout,
                                   max_delay=r.tau_max, lam=1e-8, train_frac=0.5)
        print(f'\n[{name}] exact MC = {mc_ex:.3f}   (N={N})')
        srng = np.random.default_rng(7)
        for S in (500, 2000, 8000, 32000):
            psi = np.zeros((S, D), complex); psi[:, 0] = 1.0
            Fsum = np.zeros((len(x_seq), OBS.shape[0]))
            for t in range(len(x_seq)):
                phi = psi @ U_all[t].T
                pr = np.abs(phi) ** 2; pr /= pr.sum(1, keepdims=True)
                c = (np.cumsum(pr, 1) < srng.random(S)[:, None]).sum(1)
                c = np.clip(c, 0, D - 1)
                Fsum[t] = OBST[c].sum(0); psi = Psi[c]
            F_mc = Fsum / S
            rms = np.sqrt(np.mean((F_mc[r.washout:] - F_ex[r.washout:]) ** 2))
            _, mc_s = memory_capacity(F_mc[r.washout:], x_seq, washout=r.washout,
                                      max_delay=r.tau_max, lam=1e-6, train_frac=0.5)
            print(f'    shots={S:>6d}  feature RMS={rms:.5f}  finite-shot MC={mc_s:.3f}')


def _ctrl_rank(r, theta, omega, tau, offsets, gains):
    """Controllability rank of the input-driven linear map about x=0
    (the count of well-excited modes = the integer ceiling of MC)."""
    D = r.DIM
    eps = 1e-4
    grid = np.array([0.0, eps, -eps])
    U = r.U_all(omega, tau, offsets, gains, grid)
    Psi = r.rc.rotated_basis(theta)
    T = np.abs(U @ Psi.T) ** 2
    T0, dTdx = T[0], (T[1] - T[2]) / (2 * eps)
    w, V = np.linalg.eig(T0)
    qstar = np.real(V[:, int(np.argmin(np.abs(w - 1.0)))])
    qstar /= qstar.sum()
    b = dTdx @ qstar
    C = np.empty((D, D)); v = b.copy()
    for j in range(D):
        C[:, j] = v; v = T0 @ v
    sv = np.linalg.svd(C, compute_uv=False)
    return int((sv > 1e-3 * sv[0]).sum()) if sv[0] > 0 else 0


def verify_best():
    """Reconfirm the optimized configs: controllability rank per mode (the
    mechanism), exact MC, and a trajectory cross-check on the best one."""
    data = json.loads((REPO / 'scripts' / 'rydberg_mc_result.json').read_text())
    n, m = data['n'], data['m']
    r = RydbergExactMC(n, m, C6=data['C6'])
    N, D = r.N, r.DIM
    x_seq = np.random.default_rng(0).uniform(-1, 1, 1500)
    print(f'controllability rank (= active modes) by coupling mode (bound {2**N-1}):')
    best_overall = None
    for mode in ('global', 'disorder', 'persite'):
        b = data['best'][mode]
        off, gv = np.array(b['offsets']), np.array(b['gains'])
        rank = _ctrl_rank(r, b['theta'], b['omega'], b['tau'], off, gv)
        emc = r.mc(b['theta'], b['omega'], b['tau'], off, gv, x_seq)[0]
        print(f"  {mode:9s}: exact MC={emc:.3f}  controllable modes={rank}/{2**N-1}")
        if best_overall is None or emc > best_overall[1]:
            best_overall = (mode, emc, b, off, gv)

    mode, emc, b, off, gv = best_overall
    print(f'\ntrajectory cross-check on best ({mode}, exact MC {emc:.2f}):')
    U_all = r.U_all(b['omega'], b['tau'], off, gv, x_seq)
    Psi = r.rc.rotated_basis(b['theta']); OBS = r.rc.OBS; OBST = OBS.T
    F_ex = r.rc.features_from_T(np.abs(U_all @ Psi.T) ** 2)
    srng = np.random.default_rng(7)
    for S in (1000, 4000, 16000, 64000):
        psi = np.zeros((S, D), complex); psi[:, 0] = 1.0
        Fsum = np.zeros((len(x_seq), OBS.shape[0]))
        for t in range(len(x_seq)):
            phi = psi @ U_all[t].T
            pr = np.abs(phi) ** 2; pr /= pr.sum(1, keepdims=True)
            c = (np.cumsum(pr, 1) < srng.random(S)[:, None]).sum(1)
            c = np.clip(c, 0, D - 1)
            Fsum[t] = OBST[c].sum(0); psi = Psi[c]
        F_mc = Fsum / S
        rms = np.sqrt(np.mean((F_mc[r.washout:] - F_ex[r.washout:]) ** 2))
        mc_s = memory_capacity(F_mc[r.washout:], x_seq, washout=r.washout,
                               max_delay=r.tau_max, lam=1e-6, train_frac=0.5)[1]
        print(f'    shots={S:>6d}  feature RMS={rms:.5f}  finite-shot MC={mc_s:.3f}')


def _fs_curve(r, b, shots, x_seq, lam_eval=1e-6):
    U = r.U_all(b['omega'], b['tau'], np.array(b['offsets']), np.array(b['gains']), x_seq)
    Psi = r.rc.rotated_basis(b['theta']); OBST = r.rc.OBS.T; D = r.DIM
    Fex = r.rc.features_from_T(np.abs(U @ Psi.T) ** 2)
    emc = memory_capacity(Fex[r.washout:], x_seq, washout=r.washout,
                          max_delay=r.tau_max, lam=1e-8, train_frac=0.5)[1]
    out = []; srng = np.random.default_rng(7)
    for S in shots:
        psi = np.zeros((S, D), complex); psi[:, 0] = 1.0
        Fsum = np.zeros((len(x_seq), r.rc.OBS.shape[0]))
        for t in range(len(x_seq)):
            phi = psi @ U[t].T; pr = np.abs(phi) ** 2; pr /= pr.sum(1, keepdims=True)
            c = (np.cumsum(pr, 1) < srng.random(S)[:, None]).sum(1); c = np.clip(c, 0, D - 1)
            Fsum[t] = OBST[c].sum(0); psi = Psi[c]
        out.append(float(memory_capacity((Fsum / S)[r.washout:], x_seq,
                   washout=r.washout, max_delay=r.tau_max, lam=lam_eval, train_frac=0.5)[1]))
    return float(emc), out


def n6summary():
    """Verify the N=6 (2x3) optimum: re-evaluate exact MC on a LONGER sequence,
    controllability rank, and a finite-shot curve, per coupling mode.
    Writes scripts/rydberg_mc_n6_summary.json for the notebook."""
    data = json.loads((REPO / 'scripts' / 'rydberg_mc_n6_result.json').read_text())
    n, m, C6 = data['n'], data['m'], data['C6']
    r = RydbergExactMC(n, m, C6=C6)
    x = np.random.default_rng(1).uniform(-1, 1, 1000)     # longer than the search
    shots = [1000, 4000, 16000]                           # 64-dim sim: keep light
    rows = []
    for mode in ('global', 'disorder', 'persite'):
        b = data['best'][mode]
        rank = _ctrl_rank(r, b['theta'], b['omega'], b['tau'],
                          np.array(b['offsets']), np.array(b['gains']))
        emc, fs = _fs_curve(r, b, shots, x)
        rows.append(dict(mode=mode, exact_mc=emc, ctrl_rank=rank, finite_shot=fs))
        print(f'  {mode:9s}: exact MC={emc:.2f}  controllable modes={rank}/{2**(n*m)-1}'
              f'  finite-shot={[round(v,2) for v in fs]}')
    out = REPO / 'scripts' / 'rydberg_mc_n6_summary.json'
    out.write_text(json.dumps(dict(n=n, m=m, C6=C6, bound=2 ** (n * m) - 1,
                                   shots=shots, rows=rows), indent=2))
    print(f'wrote {out}')


def summary():
    """Collect the headline numbers (exact MC, controllability rank, finite-shot
    curves) for the notebook into scripts/rydberg_mc_summary.json."""
    ex = json.loads((REPO / 'scripts' / 'rydberg_mc_result.json').read_text())
    rob = json.loads((REPO / 'scripts' / 'rydberg_mc_robust_result.json').read_text())
    n, m, C6 = ex['n'], ex['m'], ex['C6']
    r = RydbergExactMC(n, m, C6=C6)
    x = np.random.default_rng(0).uniform(-1, 1, 1500)
    shots = [1000, 4000, 16000, 64000]
    rows = []
    for train, data, modes in [('exact', ex, ('global', 'disorder', 'persite')),
                               ('robust', rob, ('global', 'persite'))]:
        for mode in modes:
            b = data['best'][mode]
            rank = _ctrl_rank(r, b['theta'], b['omega'], b['tau'],
                              np.array(b['offsets']), np.array(b['gains']))
            emc, fs = _fs_curve(r, b, shots, x)
            rows.append(dict(train=train, mode=mode, exact_mc=emc, ctrl_rank=rank,
                             finite_shot=fs, mc_tau=b['mc_tau'][:8]))
            print(f'{train:6s} {mode:8s}: exact={emc:.2f} rank={rank} fs={[round(v,2) for v in fs]}')
    out = REPO / 'scripts' / 'rydberg_mc_summary.json'
    out.write_text(json.dumps(dict(n=n, m=m, C6=C6, bound=2 ** (n * m) - 1,
                                   shots=shots, rows=rows), indent=2))
    print(f'wrote {out}')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'explore'
    if cmd == 'explore':
        explore()
    elif cmd == 'verify':
        verify(n=2, m=2, C6=4.0)
    elif cmd == 'verify_best':
        verify_best()
    elif cmd == 'robust':
        # finite-shot-robust training (larger ridge) -> usable MC
        optimize(n=2, m=2, C6=4.0, lam=1e-3,
                 out_name='rydberg_mc_robust_result.json')
    elif cmd == 'summary':
        summary()
    elif cmd == 'n6summary':
        n6summary()
    elif cmd == 'narma':
        narma_optimize(n=2, m=2, C6=4.0)
    elif cmd == 'n6':
        # full 2x3 (N=6, bound 63) optimization; lean DE (polish dominates) on a
        # short sequence, verified on a longer one afterwards.
        optimize(n=2, m=3, C6=4.0, seeds=(1, 2, 3), maxiter=12, popsize=8,
                 seq_len=300, out_name='rydberg_mc_n6_result.json')
    else:
        optimize(n=2, m=2, C6=4.0)
