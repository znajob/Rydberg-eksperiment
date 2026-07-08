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
# NB: ``b`` was model-selected on this same fixed input, so nmse_ex is an
# idealized ceiling, not generalization (see the note and rydberg_mc_optimize
# ._fresh_narma_nmse: fresh random inputs give NMSE ~ 0.46).
pred, ytrue, nmse_ex = ridge_fit(Fex, y10, WO)

fig, (axC, axM, axD) = plt.subplots(1, 3, figsize=(15.5, 4.0))
# (a) one-step (teacher-forced) NARMA-10
tt = np.arange(len(ytrue))
axC.plot(tt, ytrue, '-', color='k', lw=2, label='NARMA-10 target')
axC.plot(tt, pred, '--', color='C3', lw=1.5, label=f'1-step (NMSE={nmse_ex:.1e})')
axC.set_xlabel('test step'); axC.set_ylabel('output')
axC.set_xlim(0, 160); axC.set_title('(a) one-step prediction (teacher-forced)')
axC.legend(fontsize=8); axC.grid(alpha=0.3)

# (b) fully autonomous (closed-loop) free-running prediction of a signal
bmc = MC['persite']                       # high-memory config (input range ~[-1,1])
om, ta = bmc['omega'], bmc['tau']
offa, ga = np.array(bmc['offsets']), np.array(bmc['gains'])
Psa = r.rc.rotated_basis(bmc['theta'])
tt2 = np.arange(2000)
sg = 0.6 * np.sin(2 * np.pi * tt2 / 9.0) + 0.4 * np.sin(2 * np.pi * tt2 / 14.0)
sg = sg / np.abs(sg).max()                # quasi-periodic target in [-1,1]
Ta = np.abs(r.U_all(om, ta, offa, ga, sg) @ Psa.T) ** 2
Fa = r.rc.features_from_T(Ta)
Xa = np.column_stack([np.ones(len(Fa)), Fa]); tgt = np.roll(sg, -1)
ntr_a = 1200
wa = np.linalg.solve(Xa[WO:ntr_a].T @ Xa[WO:ntr_a] + 1e-7 * np.eye(Xa.shape[1]),
                     Xa[WO:ntr_a].T @ tgt[WO:ntr_a])
q = np.full(D, 1.0 / D)
for k in range(ntr_a):
    q = Ta[k] @ q
H = 80; pa = []
for k in range(H):
    sh = wa @ np.concatenate([[1.0], r.rc.OBS @ q]); pa.append(sh)
    Uk = r.U_all(om, ta, offa, ga, np.array([sh]))[0]
    q = (np.abs(Uk @ Psa.T) ** 2) @ q
pa = np.array(pa); ta_true = sg[ntr_a:ntr_a + H]
nrmse_a = np.sqrt(np.mean((pa - ta_true) ** 2) / np.var(ta_true))
axM.plot(np.arange(H), ta_true, '-', color='k', lw=2, label='target')
axM.plot(np.arange(H), pa, '--', color='C0', lw=1.5,
         label=f'autonomous (NRMSE={nrmse_a:.2f})')
axM.set_xlabel('autonomous step'); axM.set_ylabel('output')
axM.set_title('(b) fully autonomous (closed-loop)')
axM.legend(fontsize=8); axM.grid(alpha=0.3)

# (c) finite-shot NARMA-10 NMSE vs shot budget
shots = [500, 2000, 8000, 32000]
LAM_FS = 1e-5                             # ridge used for the finite-shot fits
nmse_fs = []
for S in shots:
    Fmc = traj_features(b, u, S)
    nmse_fs.append(ridge_fit(Fmc, y10, WO, lam=LAM_FS)[2])
# The exact reference line must use the SAME ridge as the finite-shot points:
# the S->inf asymptote of the finite-shot curve is the exact NMSE at LAM_FS,
# which is ~8x above the lam=1e-6 value nmse_ex used in panel (a); plotting
# the 1e-6 line here would misleadingly suggest the curve never converges.
nmse_ex_fs = ridge_fit(Fex, y10, WO, lam=LAM_FS)[2]
axD.loglog(shots, nmse_fs, 'o-', color='C2', label='finite shots')
axD.axhline(nmse_ex_fs, ls='--', color='k', alpha=0.6,
            label=f'exact, same ridge ({nmse_ex_fs:.0e})')
axD.set_xlabel('shots $S$ per sequence'); axD.set_ylabel('NARMA-10 test NMSE')
axD.set_title('(c) shot budget (nonlinear task)')
axD.legend(fontsize=8); axD.grid(alpha=0.3, which='both')
plt.tight_layout(); fig.savefig(FIG / 'narma_experiment.png', dpi=140, bbox_inches='tight')
print(f'wrote {FIG / "narma_experiment.png"}')
print(f'autonomous NRMSE over {H} steps = {nrmse_a:.3f}')

# ---- numbers for the expectations table ----
print('\nNARMA-10 (per-site) NMSE vs shots:',
      {S: round(v, 4) for S, v in zip(shots, nmse_fs)},
      f' exact(lam={LAM_FS:.0e})', round(nmse_ex_fs, 5),
      ' exact(lam=1e-06)', round(nmse_ex, 5))
print('MC persite regime: theta=%.2f omega=%.2f tau=%.2f' % (b['theta'], b['omega'], b['tau']))
