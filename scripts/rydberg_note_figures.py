"""Generate the experiment-oriented figures for note/qrc_rydberg_note.tex:

  mc_experiment.png    -- (left) memory profile MC_tau vs delay, by input-coupling
                          mode; (right) MC vs the conditional-rotation angle vartheta
                          (the dissipative edge).
  narma_experiment.png -- (left) NARMA-10 prediction overlaid on the target;
                          (right) NARMA-10 test NMSE vs shot budget.

Also prints the finite-shot MC / NARMA numbers used in the note's expectations
table. Run: python3 scripts/rydberg_note_figures.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
from rydberg_mc_optimize import RydbergExactMC, _ryd_features  # noqa: E402
from rydberg_qrc.train import memory_capacity  # noqa: E402
from rydberg_qrc.tasks import narma, narma_input  # noqa: E402

FIG = REPO / 'note' / 'figures'
r = RydbergExactMC(2, 2, C6=4.0)
N, D, WO = r.N, r.DIM, 100
MC = json.loads((REPO / 'scripts' / 'rydberg_mc_result.json').read_text())['best']
NAR = json.loads((REPO / 'scripts' / 'rydberg_narma_result.json').read_text())['best']


def ridge_fit(F, y, washout, lam=1e-6, train_frac=0.5):
    F, y = F[washout:], np.asarray(y, float)[washout:]
    X = np.column_stack([np.ones(len(F)), F]); ntr = int(len(X) * train_frac)
    w = np.linalg.solve(X[:ntr].T @ X[:ntr] + lam * np.eye(X.shape[1]), X[:ntr].T @ y[:ntr])
    pred = X[ntr:] @ w
    nmse = np.mean((pred - y[ntr:]) ** 2) / np.var(y[ntr:])
    return pred, y[ntr:], float(nmse)


def traj_features(b, x, S, seed=7):
    U = r.U_all(b['omega'], b['tau'], np.array(b['offsets']), np.array(b['gains']), x)
    Psi = r.rc.rotated_basis(b['theta']); OBST = r.rc.OBS.T
    rng = np.random.default_rng(seed)
    psi = np.zeros((S, D), complex); psi[:, 0] = 1.0
    Fsum = np.zeros((len(x), r.rc.OBS.shape[0]))
    for t in range(len(x)):
        phi = psi @ U[t].T; pr = np.abs(phi) ** 2; pr /= pr.sum(1, keepdims=True)
        c = (np.cumsum(pr, 1) < rng.random(S)[:, None]).sum(1); c = np.clip(c, 0, D - 1)
        Fsum[t] = OBST[c].sum(0); psi = Psi[c]
    return Fsum / S


# ===================== Figure 1: MC experiment =====================
x_mc = np.random.default_rng(0).uniform(-1, 1, 2000)
fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.2))
for mode, col in [('global', 'C0'), ('disorder', 'C1'), ('persite', 'C2')]:
    b = MC[mode]
    F = _ryd_features(r, b['theta'], b['omega'], b['tau'],
                      np.array(b['offsets']), np.array(b['gains']), x_mc)
    mcs, tot = memory_capacity(F[WO:], x_mc, washout=WO, max_delay=15, lam=1e-8, train_frac=0.5)
    axA.plot(np.arange(len(mcs)), mcs, 'o-', ms=4, color=col,
             label=f'{mode}  (MC={tot:.1f})')
axA.set_xlabel(r'delay $\tau$ (steps)'); axA.set_ylabel(r'MC$_\tau$')
axA.set_title('Memory profile: how far back the reservoir recalls')
axA.set_xlim(-0.3, 10); axA.legend(); axA.grid(alpha=0.3)

b = MC['persite']
thetas = np.linspace(0.05, np.pi - 0.05, 28)
mc_th = []
for th in thetas:
    F = _ryd_features(r, th, b['omega'], b['tau'],
                      np.array(b['offsets']), np.array(b['gains']), x_mc)
    mc_th.append(memory_capacity(F[WO:], x_mc, washout=WO, max_delay=15, lam=1e-8, train_frac=0.5)[1])
axB.plot(thetas, mc_th, '-', color='C2')
i_opt = int(np.argmax(mc_th))
axB.plot(thetas[i_opt], mc_th[i_opt], 'o', color='C3',
         label=fr'optimum $\vartheta\approx{thetas[i_opt]:.2f}$')
axB.set_xlabel(r'conditional-rotation angle $\vartheta$')
axB.set_ylabel(r'MC$_\mathrm{total}$')
axB.set_title('Dissipative edge: tuning the partial reset')
axB.legend(); axB.grid(alpha=0.3)
plt.tight_layout(); fig.savefig(FIG / 'mc_experiment.png', dpi=140, bbox_inches='tight')
print(f'wrote {FIG / "mc_experiment.png"}')

# ===================== Figure 2: NARMA experiment =====================
u = narma_input(800); y10 = narma(u, 10)
b = NAR['10_persite']
Fex = _ryd_features(r, b['theta'], b['omega'], b['tau'],
                    np.array(b['offsets']), np.array(b['gains']), u)
pred, ytrue, nmse_ex = ridge_fit(Fex, y10, WO)

fig, (axC, axD) = plt.subplots(1, 2, figsize=(11, 4.2))
tt = np.arange(len(ytrue))
axC.plot(tt, ytrue, '-', color='k', lw=2, label='NARMA-10 target')
axC.plot(tt, pred, '--', color='C3', lw=1.5, label=f'reservoir (NMSE={nmse_ex:.1e})')
axC.set_xlabel('test step'); axC.set_ylabel('output')
axC.set_xlim(0, 160); axC.set_title('NARMA-10: reservoir tracks the target')
axC.legend(); axC.grid(alpha=0.3)

shots = [500, 2000, 8000, 32000]
nmse_fs = []
for S in shots:
    Fmc = traj_features(b, u, S)
    nmse_fs.append(ridge_fit(Fmc, y10, WO, lam=1e-5)[2])
axD.loglog(shots, nmse_fs, 'o-', color='C2', label='finite shots')
axD.axhline(nmse_ex, ls='--', color='k', alpha=0.6, label=f'exact ({nmse_ex:.0e})')
axD.set_xlabel('shots $S$ per sequence'); axD.set_ylabel('NARMA-10 test NMSE')
axD.set_title('Shot budget needed for the nonlinear task')
axD.legend(); axD.grid(alpha=0.3, which='both')
plt.tight_layout(); fig.savefig(FIG / 'narma_experiment.png', dpi=140, bbox_inches='tight')
print(f'wrote {FIG / "narma_experiment.png"}')

# ---- numbers for the expectations table ----
print('\nNARMA-10 (per-site) NMSE vs shots:',
      {S: round(v, 4) for S, v in zip(shots, nmse_fs)}, ' exact', round(nmse_ex, 5))
print('MC persite regime: theta=%.2f omega=%.2f tau=%.2f' % (b['theta'], b['omega'], b['tau']))
