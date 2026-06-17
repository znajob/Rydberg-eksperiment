"""Better finite-shot memory capacity for the N=3 trajectory RC.

The MC=7-saturating N=3 optimum is finite-shot fragile: its deep delay taps live
in exponentially weakly-controllable modes, so a real (finite-shot) readout only
recovers MC ~0.8 at 32k shots. That optimum was found by maximizing the EXACT
(lambda->0) MC, which rewards sharp taps in weak modes.

This experiment trades exact MC for finite-shot robustness by maximizing the MC
at a LARGER training ridge ``lam``. A bigger lambda penalizes the high-weight
weak-mode readouts, so the optimizer packs memory into well-conditioned modes --
exactly the modes that survive a 1/sqrt(shots) noise floor. We then measure the
REAL finite-shot MC (from-scratch pure-state trajectory simulation) for each
resulting reservoir and map the exact-vs-accessible trade-off.

Usage:  python3 scripts/shot_robust_n3.py
Writes  scripts/shot_robust_n3_result.json  and (if matplotlib) a figure.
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

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from optimize_nqubit_rc import StructuredAnsatz, _struct_worker  # noqa: E402
from rydberg_qrc.train import memory_capacity  # noqa: E402
from verify_nqubit_rc import exact_features  # noqa: E402

WASHOUT, TAU = 100, 15
SHOTS = [1000, 4000, 16000, 64000, 256000]
# training ridges to compare (1e-8 = the exact-MC baseline, from the cached JSON)
LAMS_SEARCH = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def build(params, depth):
    sa = StructuredAnsatz(3, depth=depth)
    params = np.asarray(params, dtype=float)
    theta = sa.unpack(params)[2]

    def U_of_x(x):
        U, _ = sa.U_all(params, np.array([x]))
        return U[0]
    return U_of_x, theta, sa.rc.rotated_basis(theta), sa.rc.OBS


def exact_mc(U_of_x, Psi, OBS, L=8000, lam_eval=1e-8, seed=7):
    xv = np.random.default_rng(seed).uniform(-1, 1, L)
    F = exact_features(U_of_x, Psi, OBS, xv)
    _, tot = memory_capacity(F[WASHOUT:], xv, washout=WASHOUT, max_delay=TAU,
                             lam=lam_eval, train_frac=0.5)
    return float(tot)


def finite_shot_curve(U_of_x, Psi, OBS, shots_list, seq_len=1000, lam_eval=1e-6,
                      seed=11, noise_seed=2024):
    D = Psi.shape[0]
    xv = np.random.default_rng(seed).uniform(-1, 1, seq_len)
    Us = [U_of_x(x) for x in xv]; OBST = OBS.T
    rng = np.random.default_rng(noise_seed)
    curve = []
    for S in shots_list:
        psi = np.zeros((S, D), complex); psi[:, 0] = 1.0
        Fsum = np.zeros((seq_len, OBS.shape[0]))
        for t in range(seq_len):
            phi = psi @ Us[t].T
            pr = np.abs(phi) ** 2; pr /= pr.sum(1, keepdims=True)
            c = (np.cumsum(pr, 1) < rng.random(S)[:, None]).sum(1)
            c = np.clip(c, 0, D - 1)
            Fsum[t] = OBST[c].sum(0); psi = Psi[c]
        Fmc = Fsum / S
        _, m = memory_capacity(Fmc[WASHOUT:], xv, washout=WASHOUT, max_delay=TAU,
                               lam=lam_eval, train_frac=0.5)
        curve.append(float(m))
    return curve


def main():
    x_seq = np.random.default_rng(0).uniform(-1, 1, 700)
    # --- search a robust optimum at each training ridge (one combined pool) ---
    cfgs = [dict(N=3, depth=d, seed=s, maxiter=12, popsize=12, tau_max=TAU,
                 washout=WASHOUT, x_seq=x_seq, lam=lam)
            for lam in LAMS_SEARCH for d in (2,) for s in (1, 2)]
    nw = min(len(cfgs), max(1, (os.cpu_count() or 2) - 1))
    print(f'searching {len(cfgs)} configs ({len(LAMS_SEARCH)} ridges x 2 depths '
          f'x 2 seeds) on {nw} workers ...')
    t0 = time.time()
    with Pool(nw) as pool:
        runs = pool.map(_struct_worker, cfgs)
    print(f'  search done in {time.time() - t0:.0f}s')
    best_per_lam = {}
    for r in runs:
        lam = r['lam']
        if lam not in best_per_lam or r['mc_total'] > best_per_lam[lam]['mc_total']:
            best_per_lam[lam] = r

    # --- include the cached exact-MC baseline (lam = 1e-8) ---
    cached = json.loads((REPO / 'scripts' / 'optimal_nqubit_rc_result.json').read_text())['N3']
    entries = [dict(lam=1e-8, depth=cached['depth'], params=cached['params'],
                    train_mc=cached['mc_total'])]
    for lam in LAMS_SEARCH:
        r = best_per_lam[lam]
        entries.append(dict(lam=lam, depth=r['depth'], params=r['params'],
                            train_mc=r['mc_total']))

    # --- evaluate exact MC + real finite-shot MC for every optimum ---
    print('\nevaluating exact + finite-shot MC for each optimum ...')
    results = []
    for e in entries:
        U_of_x, theta, Psi, OBS = build(e['params'], e['depth'])
        emc = exact_mc(U_of_x, Psi, OBS)
        t1 = time.time()
        curve = finite_shot_curve(U_of_x, Psi, OBS, SHOTS)
        rec = dict(lam=e['lam'], depth=e['depth'], theta=float(theta),
                   exact_mc=emc, shots=SHOTS, finite_shot_mc=curve,
                   params=e['params'])
        results.append(rec)
        print(f"  lam_train={e['lam']:.0e}  exact_MC={emc:5.2f}  "
              f"finite-shot MC{[round(v,2) for v in curve]}  ({time.time()-t1:.0f}s)")

    out = REPO / 'scripts' / 'shot_robust_n3_result.json'
    out.write_text(json.dumps(dict(shots=SHOTS, results=results), indent=2))
    print(f'\nwrote {out}')

    # --- best at a realistic 32k-equivalent budget (interpolate 16k/64k) ---
    def at64k(r):
        return r['finite_shot_mc'][SHOTS.index(64000)]
    best = max(results, key=at64k)
    print(f"\nBEST finite-shot MC @64k shots: {at64k(best):.2f} at lam_train="
          f"{best['lam']:.0e} (exact MC {best['exact_mc']:.2f}); "
          f"baseline lam=1e-8 gives {at64k(results[0]):.2f}.")

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 4.3))
        for r in results:
            lbl = (f"$\\lambda_{{train}}$={r['lam']:.0e} (exact {r['exact_mc']:.1f})")
            axL.semilogx(r['shots'], r['finite_shot_mc'], 'o-', label=lbl)
        axL.axhline(7, ls=':', color='k', alpha=0.6, label='bound 7')
        axL.set_xlabel('shots $S$'); axL.set_ylabel(r'finite-shot MC$_\mathrm{total}$')
        axL.set_title('Finite-shot MC vs shots (per training ridge)')
        axL.legend(fontsize=7); axL.grid(alpha=0.3, which='both')
        # trade-off: exact MC vs finite-shot MC at 64k
        ex = [r['exact_mc'] for r in results]
        fs = [at64k(r) for r in results]
        axR.plot(ex, fs, 'o-', color='C2')
        for r, x, y in zip(results, ex, fs):
            axR.annotate(f"{r['lam']:.0e}", (x, y), textcoords='offset points',
                         xytext=(5, -3), fontsize=7)
        axR.set_xlabel(r'exact MC ($\lambda\to0$)')
        axR.set_ylabel('finite-shot MC @ 64k shots')
        axR.set_title('Exact vs accessible: the trade-off')
        axR.grid(alpha=0.3)
        plt.tight_layout()
        fig_dir = REPO / 'figures' / 'optimal_2qubit_rc'
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / '04_shot_robust_n3.png', dpi=140, bbox_inches='tight')
        print(f"wrote {fig_dir / '04_shot_robust_n3.png'}")
    except Exception as ex:  # noqa: BLE001
        print('plot skipped:', ex)


if __name__ == '__main__':
    main()
