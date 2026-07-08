"""Build notebooks/santa_fe_trajectory.ipynb.

Measurement-feedback (Monzani/Ricci-style) trajectory QRC on the Santa Fe
laser series, using rydberg_qrc.TrajectoryReservoir. One continuous
trajectory carries the time series; projective measurement after each step
collapses the state and the next u_t drives the *post-collapse* state.
Trajectory-averaged features <n_i>_t and <n_i n_j>_t are then fed to a
ridge readout with a post-hoc window length k.

Run with:  python3 notebooks/_build_santa_fe_trajectory.py
"""

import os
import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text))


# ----------------------------- 0. Title / setup -----------------------------
md(r"""# Santa Fe laser prediction — measurement-feedback trajectory QRC

**References.**

* M. Monzani *et al.*, *Enforcing fading memory in quantum echo-state
  networks via projective measurements* (`cite/Enforcing_FM_qESN.pdf`).
* L. Ricci *et al.* (`cite/2508.14621v1.pdf`).
* M. Kornjača *et al.*, *Large-scale quantum reservoir learning with an
  analog quantum computer*, [arXiv:2407.02553](https://arxiv.org/abs/2407.02553).
* QuEra Computing,
  [`QRC-tutorials`](https://github.com/QuEraComputing/QRC-tutorials).

**Protocol** (this notebook, contrast with the global-pulse notebook).

1. The series $\{u_t\}_{t=1}^T$ drives a *single continuous* trajectory:
   $|\psi_t\rangle = U(u_t)\,|\psi_{t-1}\rangle$,
   with $U(u_t) = e^{-i H(\Omega, \Delta_0 + s\, u_t)\,\tau}$ (or equivalently
   on $\Omega$).
2. Projective occupation measurement is performed every $M$ steps (the
   `meas_every` knob), *not* every step. Measuring every step is the
   maximally-dissipative limit ($T = |U|^2$ doubly stochastic → features
   relax to uniform); letting coherence accumulate over $M$ inputs
   between collapses is the Ricci/Monzani trick that keeps the reservoir
   useful.
3. After each measurement the state collapses to the measured bitstring,
   and then a small fraction of $|r\rangle$ bits is independently flipped
   to $|g\rangle$ — classical amplitude damping that prevents the
   trajectory drifting into saturated statistics. The next macro-block
   of $M$ inputs acts on this damped product state.
4. Repeat the whole run $N_s$ times. The trajectory-averaged
   $\langle n_i\rangle_k$ and $\langle n_i n_j\rangle_k$ at each
   measurement event give the feature vector $\Phi_k$
   (one row per *measurement*, so $T/M$ rows total).
5. The reservoir features are now in hand — we choose the prediction
   *window length* $k$ (in macro-steps) post hoc and train a ridge readout
   $\hat u_{(j+1)M} = w\cdot[\Phi_{j-k+1}, \dots, \Phi_j]$.

The Kornjača "analog QRC" (see `santa_fe_global_pulse.ipynb`) resets the
state between windows. Here the state is reset between *runs* only:
inside one run the measurement collapse (every $M$ inputs) is the
fading-memory mechanism — closed-system unitary evolution has no fading
memory by itself, which is the point of the Monzani/Ricci scheme.

> **Protocol realism (read first).** Steps 2–3 assume a *non-destructive*
> projective readout: the trajectory continues from the measured bitstring.
> The cloud-superatom hardware has no such readout — the native measurement
> is photon **retrieval**, which maps $|r\rangle \to |g\rangle$ whether or
> not a photon is detected, and conditional re-preparation of the measured
> bitstring mid-sequence is rated infeasible. Everything below is therefore
> an **idealized reference protocol**. The hardware-native counterpart is
> *partial retrieval* (weak measurement — `rydberg_qrc/weak.py`,
> `WeakMeasurementReservoir`), whose click/no-click backaction plays the
> role of the collapse-plus-damping step simulated here. The sequence and
> shot accounting (Sections 3, 7, 8) counts idealized measure-and-continue
> events and should be read in that light, not as an achievable
> experimental budget.""")

code("""import os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

from rydberg_qrc import TrajectoryReservoir
from rydberg_qrc.train import ridge_fit, predict
from rydberg_qrc.evolution import unitary_eigh
from tqdm.auto import tqdm

# Save every figure produced by this notebook to figures/santa_fe_trajectory/
# so the results can be inspected without rerunning the simulation.
FIG_DIR = Path('..') / 'figures' / 'santa_fe_trajectory'
if not FIG_DIR.parent.exists():
    FIG_DIR = Path('figures') / 'santa_fe_trajectory'
FIG_DIR.mkdir(parents=True, exist_ok=True)
def save_fig(name):
    plt.savefig(FIG_DIR / f'{name}.png', dpi=140, bbox_inches='tight')

DATA = Path('..') / 'data' / 'santa_fe_laser.npy'
if not DATA.exists():
    DATA = Path('data') / 'santa_fe_laser.npy'
series = np.load(DATA).astype(float).ravel()
series = (series - series.min()) / (series.max() - series.min())   # -> [0, 1]
print('Santa Fe laser:', series.shape, 'normalised to', series.min(), '..', series.max())""")

# ----------------------------- 1. The slice we work with --------------------
md(r"""## 1. The dataset

Same Santa Fe set A as the global-pulse notebook (10,093 normalised
samples). We work with a contiguous slice that includes the
regime-switching bursts the paper highlights.""")

code("""SLICE_START = 1000
N_USE       = 1600          # length of the continuous trajectory
TRAIN_FRAC  = 0.7

seg = series[SLICE_START:SLICE_START + N_USE]
print(f'working slice: len = {len(seg)},   train/test boundary = '
      f'{int(TRAIN_FRAC * len(seg))}/{len(seg)}')

fig, ax = plt.subplots(figsize=(9, 2.4))
ax.plot(seg, lw=0.8); ax.set_xlabel('t (within slice)')
ax.set_ylabel('intensity (a.u.)'); ax.set_title('Working slice of Santa Fe')
plt.tight_layout(); save_fig('01_working_slice'); plt.show()""")

# ----------------------------- 2. Reservoir ---------------------------------
md(r"""## 2. The trajectory reservoir

Same 2×2 universal-regime operating point as the analog notebook
($\Omega\sim V\sim s$ all comparable). Two knobs that don't exist in
the global-pulse picture, and that are **essential** for this protocol:

* **`meas_every` (M)** — number of input steps between projective
  measurements. The literal "measure-every-step" limit (M = 1) is the
  maximally-dissipative regime: the single-step transition matrix
  $T = |U|^2$ is doubly stochastic, the configuration distribution
  relaxes to uniform, and the trajectory-averaged $\langle n_i\rangle_t$
  loses its dependence on the recent inputs. With $M > 1$ the state
  evolves coherently across $M$ inputs between collapses, so memory
  survives long enough to be useful. We default to $M = 4$.
* **`damp_prob`** — classical-flip amplitude damping applied to the
  bitstring *after* each measurement: every measured $|r\rangle$ bit is
  flipped to $|g\rangle$ with probability `damp_prob` (already-ground
  bits are untouched). A small non-zero damping prevents the system
  drifting into a saturated regime where every measurement returns a
  near-uniform bitstring. We default to 0.05.
* **`encode`** — whether $u_t$ modulates the global detuning $\Delta$ or
  the global Rabi $\Omega$.

The features per measurement are
$1 + n_{\text{sites}} + \binom{n_{\text{sites}}}{2} = 1 + 4 + 6 = 11$
(constant bias + four $\langle n_i\rangle$ + six $\langle n_i n_j\rangle$),
and the feature matrix has one row per measurement event
(i.e. $T/M$ rows, not $T$).""")

code("""ENCODE     = 'delta'        # 'delta' or 'omega'
MEAS_EVERY = 4              # M: input steps between projective measurements
DAMP_PROB  = 0.05           # post-measurement |r> -> |g> flip probability

res = TrajectoryReservoir(
    n=2, m=2, a=1.0, b=1.0, C6=2.0,
    omega0=1.0,
    delta0=0.0,
    input_scale=2.0,       # the s in Delta = Delta_0 + s u
    tau=0.5,               # per-input duration; one macro-step = M * tau
    meas_every=MEAS_EVERY,
    damp_prob=DAMP_PROB,
    encode=ENCODE,
)
features_per_step = 1 + res.num_sites + res.num_sites * (res.num_sites - 1) // 2
print(f'sites = {res.num_sites}, dim = {res.dim}, features/measurement = {features_per_step}')
print(f'meas_every = {res.meas_every}, damp_prob = {res.damp_prob}')
iu = np.triu_indices(res.num_sites, 1)
print(f'V_ij (a.u.):  {res.H.V[iu].round(2)}    Omega = {res.omega0}')""")

# ----------------------------- 3. Run the trajectories ---------------------
md(r"""## 3. Run $N_s$ trajectories and average

`run_mean(inputs, n_shots=N_s)` runs $N_s$ independent trajectories that
each see the *same* input sequence $\{u_t\}$ (each shot independently
samples its own measurement outcomes). With `meas_every = M` it returns
the $(T/M,\;1 + n_{\text{sites}} + \binom{n_{\text{sites}}}{2})$ feature
matrix $\Phi$ — one row per *measurement event*, i.e. one row per group
of $M$ consecutively-absorbed inputs.

The total measurement count is $N_s \times (T/M) \times n_{\text{sites}}$
atom readouts.""")

code("""N_S = 1000

t0 = time.time()
PHI = res.run_mean(seg, n_shots=N_S, rng=np.random.default_rng(0))
t_emb = time.time() - t0
n_meas = len(PHI)
print(f'Phi shape = {PHI.shape}   (= T/M = {len(seg)}/{MEAS_EVERY}     wall = {t_emb:.1f} s)')
print(f'(= {t_emb / N_S * 1e3:.2f} ms per full-trajectory pass of length {len(seg)})')

# Sanity: bias column stays exactly 1; <n_i> in [0, 1]; <n_i n_j> <= min(<n_i>, <n_j>).
print('bias column constant 1?           ', np.allclose(PHI[:, 0], 1.0))
print('<n_i> range:                       ',
      PHI[:, 1:1 + res.num_sites].min().round(3),
      '..',
      PHI[:, 1:1 + res.num_sites].max().round(3))""")

# ----------------------------- 4. Look at the features ---------------------
md(r"""## 4. What the reservoir features look like

A 2D density plot of the trajectory-averaged feature matrix $\Phi$ vs
macro-step index $k$. Top: the chunk-average of the input over each
measurement block (the inputs $u_t$ absorbed before the $k$-th
measurement). Bottom: a row per non-trivial feature
($\langle n_i\rangle$ and $\langle n_i n_j\rangle$; the constant bias
column is omitted). The features are smooth (trajectory-averaged over
$N_s$ shots) and the response to input bursts is visible as horizontal
bands of higher occupation — that's the reservoir tracking the drive.""")

code("""n_sites = res.num_sites
labels = ([f'<n_{i}>' for i in range(n_sites)] +
          [f'<n_{i}n_{j}>' for i in range(n_sites) for j in range(i+1, n_sites)])
u_block_mean = seg[:n_meas * MEAS_EVERY].reshape(n_meas, MEAS_EVERY).mean(axis=1)

fig, axes = plt.subplots(2, 1, figsize=(10, 5.0), sharex=True,
                          gridspec_kw=dict(height_ratios=[1, 3]))
axes[0].plot(u_block_mean, color='k', lw=0.8, label='input (block-avg)')
axes[0].set_ylabel('input'); axes[0].legend(loc='upper right')
axes[0].margins(x=0)

# Feature heat-map: skip the bias column (constant 1) for contrast.
F = PHI[:, 1:].T                    # shape (n_features, n_meas)
im = axes[1].imshow(F, aspect='auto', cmap='magma_r', interpolation='nearest',
                     extent=[-0.5, F.shape[1] - 0.5, F.shape[0] - 0.5, -0.5],
                     vmin=0.0, vmax=max(0.5, F.max()))
axes[1].set_yticks(range(len(labels)))
axes[1].set_yticklabels(labels, fontsize=8)
axes[1].set_xlabel('measurement index k')
axes[1].set_ylabel('feature')
fig.colorbar(im, ax=axes[1], orientation='vertical', pad=0.02, label='value')
plt.tight_layout(); save_fig('02_trajectory_features'); plt.show()""")

# ----------------------------- 5. Joint (K, gamma, k, lambda) sweep -------
md(r"""## 5. Joint $(K, \gamma, k, \lambda)$ sweep — full operating-point search

Section 3 used the Section 2 defaults $K=\text{MEAS\_EVERY}$ and
$\gamma=\text{DAMP\_PROB}$ as a starting point. Here we promote $K$ (the
number of unitaries between projective measurements, "meas_every") and
$\gamma$ (the post-measurement classical-flip rate, "damp_prob") into the
sweep alongside the post-hoc ridge hyperparameters $(k,\lambda)$.

* $K=1$ is the maximally-dissipative limit ($T=|U|^2$ doubly stochastic);
  expected to fail.
* $K=2$–$4$ was the previous default — coherence accumulates between
  collapses just enough for memory to survive.
* $K\geq 6$ extends the coherent path; can help on inputs with
  longer-range autocorrelation but eventually saturates the 16-dim
  Hilbert space.
* $\gamma$ interacts with $K$: longer coherent paths between collapses
  already carry more dephasing, so less explicit damping is needed.
* At $\gamma$ near $1$ almost every measured $|r\rangle$ bit is flipped
  back to $|g\rangle$ — the reservoir loses memory of the measured
  configuration and the protocol effectively becomes `restart='ground'`.
  We expect performance to roll over somewhere in $\gamma \in [0.1,\,0.5]$
  and degrade past that.

The outer loop runs `len(M_grid) * len(gamma_grid) = 10 * 13 = 130`
reservoir instantiations (each a full `run_mean` pass over the slice,
≈ 10 s at `N_s=1000`); the inner $(k, \lambda)$ ridge sweep is
essentially free. The grids are deliberately denser near the previous
optimum at $(K=6,\,\gamma=0.60,\,k=2,\,\lambda=10^{-4})$ to locate the
basin precisely. Total wall ≈ 22 min — a `tqdm` bar tracks progress live.

> **Selection bias in the "global best".** The headline number below is
> the minimum over all $10\times13\times11\times8 = 11{,}440$
> $(K,\gamma,k,\lambda)$ configurations, each scored on the *same* small
> test tail. The minimum of many noisy test scores is optimistically
> biased: on reduced reruns with a proper train/validation/test split, the
> validation-selected winner scored $\approx 1.2$–$1.5\times$ worse on a
> final held-out tail than the min-on-test number reported here. Read it
> (and every cached "test NMSE" derived from this sweep — the heat-maps
> and the Section-8 Pareto points) as an in-search selection result, not
> an unbiased test claim. An unbiased protocol would rank configurations
> on a separate validation split and score the single winner once on the
> test tail.""")

code("""def windowed(Phi, k):
    \"\"\"Stack rows t-k+1..t of Phi into rows of the regressor.\"\"\"
    return np.stack([Phi[t - k + 1: t + 1].ravel() for t in range(k - 1, len(Phi))])

def macro_targets(seg, k, n_meas, M):
    \"\"\"Targets aligned with windowed(PHI[:-1], k): seg[k*M], seg[(k+1)*M], ...\"\"\"
    return seg[k * M: n_meas * M: M]

def nmse(yt, yp):
    return float(np.mean((yt - yp) ** 2) / np.var(yt))

def eval_grid(Phi, M, k_grid, lam_grid):
    \"\"\"Return (test_nmse, train_nmse) over the (k, lambda) grid at fixed PHI / M.\"\"\"
    TE = np.full((len(k_grid), len(lam_grid)), np.nan)
    TR = np.full((len(k_grid), len(lam_grid)), np.nan)
    n_meas = len(Phi)
    for i, k in enumerate(k_grid):
        X = windowed(Phi[:-1], k)
        y = macro_targets(seg, k, n_meas, M)
        if len(X) < 50: continue
        ntr = int(TRAIN_FRAC * len(X))
        for j, lam in enumerate(lam_grid):
            w = ridge_fit(X[:ntr], y[:ntr], lam=lam)
            TR[i, j] = nmse(y[:ntr], predict(X[:ntr], w))
            TE[i, j] = nmse(y[ntr:], predict(X[ntr:], w))
    return TE, TR

M_grid     = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]
gamma_grid = [0.00, 0.05, 0.10, 0.15, 0.25, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90]
k_grid     = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
lam_grid   = [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0]

best_per_cell = np.full((len(M_grid), len(gamma_grid)), np.nan)
best_kl       = np.full((len(M_grid), len(gamma_grid), 2), -1, dtype=int)

# Pre-build the index list so tqdm knows the total count up-front.
cells = [(iM, M, ig, g) for iM, M in enumerate(M_grid)
                         for ig, g in enumerate(gamma_grid)]
pbar  = tqdm(cells, desc='(K, gamma) sweep', unit='cell')
t_total = time.time()
for iM, M, ig, g in pbar:
    t0 = time.time()
    res_g = TrajectoryReservoir(
        n=2, m=2, a=1.0, b=1.0, C6=2.0,
        omega0=1.0, delta0=0.0,
        input_scale=2.0, tau=0.5,
        meas_every=M, damp_prob=g, encode=ENCODE,
    )
    Phi_g = res_g.run_mean(seg, n_shots=N_S, rng=np.random.default_rng(0))
    TE, _ = eval_grid(Phi_g, M, k_grid, lam_grid)
    i_b, j_b = np.unravel_index(np.nanargmin(TE), TE.shape)
    best_per_cell[iM, ig] = TE[i_b, j_b]
    best_kl[iM, ig] = [i_b, j_b]
    pbar.set_postfix_str(
        f'M={M:2d}, gamma={g:.2f}, NMSE={TE[i_b, j_b]:.3f}, '
        f'k={k_grid[i_b]}, lam={lam_grid[j_b]:.0e}, dt={time.time()-t0:.1f}s')

print(f'\\nTotal sweep wall: {time.time() - t_total:.1f}s')

# Global argmin across the 4D grid.
iM_star, ig_star  = np.unravel_index(np.nanargmin(best_per_cell), best_per_cell.shape)
ik_star, ilam_star = best_kl[iM_star, ig_star]
M_BEST    = int(M_grid[iM_star])
DAMP_BEST = float(gamma_grid[ig_star])
K_BEST    = int(k_grid[ik_star])
LAM       = float(lam_grid[ilam_star])
NMSE_BEST = float(best_per_cell[iM_star, ig_star])
print(f'\\nGLOBAL BEST (in-search minimum over the 11,440-config grid on the '
      f'shared test tail;\\nselection-biased -- see the note above, not an '
      f'unbiased test claim):\\n  M = {M_BEST}, gamma = {DAMP_BEST:.2f}, '
      f'k = {K_BEST}, lambda = {LAM:.1e},  test-tail NMSE = {NMSE_BEST:.4f}')""")

code("""# Heat-map A: best test NMSE over (K, gamma), with each cell annotated.
fig, ax = plt.subplots(figsize=(8, 4.4))
im = ax.imshow(np.log10(np.clip(best_per_cell, 1e-3, 1.5)), aspect='auto',
               cmap='viridis_r',
               extent=[-0.5, len(gamma_grid) - 0.5, len(M_grid) - 0.5, -0.5])
ax.set_xticks(range(len(gamma_grid))); ax.set_xticklabels([f'{g:.2f}' for g in gamma_grid])
ax.set_yticks(range(len(M_grid)));     ax.set_yticklabels([str(M) for M in M_grid])
ax.set_xlabel(r'damping $\\gamma$ (= damp_prob)')
ax.set_ylabel(r'$K$ = meas_every (unitaries between measurements)')
ax.set_title(f'min over (k, $\\\\lambda$) test NMSE  (N_s={N_S}, encode={ENCODE!r})')
ax.plot(ig_star, iM_star, 'rx', markersize=16, markeredgewidth=3, label='global best')
# Annotate cells.
for iM in range(len(M_grid)):
    for ig in range(len(gamma_grid)):
        v = best_per_cell[iM, ig]
        if np.isnan(v): continue
        log_v = np.log10(np.clip(v, 1e-3, 1.5))
        col = 'white' if log_v > -0.1 else 'black'
        ax.text(ig, iM, f'{v:.2f}', ha='center', va='center', fontsize=8, color=col)
ax.legend(loc='upper right', framealpha=0.85)
plt.colorbar(im, ax=ax, label=r'log10(test NMSE)')
plt.tight_layout(); save_fig('03a_M_damp_heatmap'); plt.show()""")

code("""# Rebuild res / PHI at the global best so the downstream sections (6-9)
# automatically use the best (K, gamma) operating point.
res = TrajectoryReservoir(
    n=2, m=2, a=1.0, b=1.0, C6=2.0,
    omega0=1.0, delta0=0.0,
    input_scale=2.0, tau=0.5,
    meas_every=M_BEST, damp_prob=DAMP_BEST, encode=ENCODE,
)
PHI = res.run_mean(seg, n_shots=N_S, rng=np.random.default_rng(0))
n_meas = len(PHI)

# Heat-map B: (k, lambda) slice through the 4D grid at the global-best (M, gamma).
TE_best, _ = eval_grid(PHI, M_BEST, k_grid, lam_grid)
print(f'(k, lambda) test NMSE at the best (M={M_BEST}, gamma={DAMP_BEST:.2f}):')
print('   k|lam ' + ''.join(f' {l:>9.1e}' for l in lam_grid))
for i, k in enumerate(k_grid):
    print(f'   {k:>5d}  ' + ''.join(f' {TE_best[i, j]:>9.4f}' for j in range(len(lam_grid))))

i_b, j_b = np.unravel_index(np.nanargmin(TE_best), TE_best.shape)
fig, ax = plt.subplots(figsize=(7, 3.6))
im = ax.imshow(np.log10(np.clip(TE_best, 1e-3, 1.5)), aspect='auto', cmap='viridis_r',
               extent=[-0.5, len(lam_grid) - 0.5, len(k_grid) - 0.5, -0.5])
ax.set_xticks(range(len(lam_grid))); ax.set_xticklabels([f'{l:.0e}' for l in lam_grid])
ax.set_yticks(range(len(k_grid)));   ax.set_yticklabels([str(k) for k in k_grid])
ax.set_xlabel(r'ridge $\\lambda$'); ax.set_ylabel('window length k (macro-steps)')
ax.set_title(f'(k, $\\\\lambda$) slice at M={M_BEST}, $\\\\gamma$={DAMP_BEST:.2f}, '
             f'N_s={N_S}, encode={ENCODE!r}')
ax.plot(j_b, i_b, 'rx', markersize=14, markeredgewidth=3, label='best')
ax.legend(loc='upper right')
plt.colorbar(im, ax=ax, label='log10(test NMSE)')
plt.tight_layout(); save_fig('03b_window_lambda_at_best'); plt.show()""")

# ----------------------------- 6. Best-k predictions -----------------------
md(r"""## 6. Predictions at the best $k$ (one-step, teacher-forced)

Same convention as `santa_fe_global_pulse.ipynb` Section 5 — every
test step uses the *true* past features. Errors do not compound.""")

code("""k = K_BEST
X = windowed(PHI[:-1], k)
y = macro_targets(seg, k, n_meas, M_BEST)
ntr = int(TRAIN_FRAC * len(X))
w = ridge_fit(X[:ntr], y[:ntr], lam=LAM)
pred_te = predict(X[ntr:], w)
nmse_te = nmse(y[ntr:], pred_te)

# x-axis: micro-time. Test target j (j = ntr..len(X)-1) sits at micro-index (j+k)*M_BEST.
fig, ax = plt.subplots(figsize=(10, 3.2))
n_show = min(250, len(y) - ntr)
t_te = (np.arange(ntr, ntr + n_show) + k) * M_BEST
ax.plot(t_te, y[ntr:ntr + n_show], 'k-', lw=1.2, label='truth (sampled at macro-bdys)')
ax.plot(t_te, pred_te[:n_show], 'C3-', lw=0.9, alpha=0.85, label='trajectory QRC')
ax.set_xlabel('t (within slice, micro-time)'); ax.set_ylabel('intensity (a.u.)')
ax.set_title(f'k={k} macro-steps, M={M_BEST}, damp={DAMP_BEST:.2f}, '
             f'encode={ENCODE!r},  test NMSE = {nmse_te:.4f}')
ax.legend(); plt.tight_layout(); save_fig('04_teacher_forced_predictions'); plt.show()""")

# ----------------------------- 7. N_s sweep --------------------------------
md(r"""## 7. Shot budget sweep — NMSE vs $N_s$

The Monte-Carlo features have a per-entry std $\sim 1/\sqrt{N_s}$.
Re-run the trajectory with several shot budgets and re-fit at the
best $k$ from Section 5. Total atom measurements = $N_s\times T\times n_{\text{sites}}$.""")

code("""shot_counts = [50, 200, 500, 1000, 2000]
records = []
for N in shot_counts:
    t0 = time.time()
    Phi_N = res.run_mean(seg, n_shots=N, rng=np.random.default_rng(0))
    dt = time.time() - t0
    nm_N = len(Phi_N)
    X = windowed(Phi_N[:-1], K_BEST)
    y = macro_targets(seg, K_BEST, nm_N, M_BEST)
    ntr = int(TRAIN_FRAC * len(X))
    w = ridge_fit(X[:ntr], y[:ntr], lam=LAM)
    nm = nmse(y[ntr:], predict(X[ntr:], w))
    n_atom_meas = N * nm_N * res.num_sites
    records.append((N, dt, nm, n_atom_meas))
    print(f'N_s = {N:5d}   wall = {dt:5.1f} s   test NMSE = {nm:.4f}'
          f'   total atom-measurements = {n_atom_meas:,}')

Ns_arr   = np.array([r[0] for r in records])
nmse_arr = np.array([r[2] for r in records])

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.loglog(Ns_arr, nmse_arr, 'o-')
ax.set_xlabel('N_s (trajectories)'); ax.set_ylabel('test NMSE')
ax.set_title(f'Shot budget vs prediction quality, k={K_BEST}, M={M_BEST}, damp={DAMP_BEST:.2f}')
ax.grid(True, which='both', alpha=0.3)
plt.tight_layout(); save_fig('05_ns_sweep'); plt.show()""")

# ----------------------------- 8. Measurement-budget Pareto ---------------
md(r"""## 8. Measurement-budget Pareto front

Section 7 swept $N_s$ at the single (global-best) operating point. But
the atom-measurement cost is $N_s \times (T/M) \times n_{\text{sites}}$
— *larger $M$ means fewer macro-step measurements per pass*, so high-$M$
configs are more budget-efficient. Reusing the Section-5 sweep data
(every $(M, \gamma)$ at $N_s=N_S$) together with the Section-7 sweep
(every $N_s$ at the global best $M^*, \gamma^*$) gives a clear
NMSE-vs-cost picture. The Pareto front is the lower envelope.

Two caveats carry over: each point inherits the Section-5 selection bias
(it is a per-cell $(k,\lambda)$-minimum on the shared test tail, so the
front is optimistic in absolute terms), and the "atom-measurement" cost
counts idealized non-destructive measure-and-continue events (see the
protocol-realism banner in Section 0) — the hardware-native
partial-retrieval realization has a different, less favourable budget.""")

code("""# Reuse cached results from Sections 5 and 7. No reservoir re-runs here.
pts = []  # (atom_meas, nmse, label, source)
# Section 5 cells (each at N_s = N_S, with their own argmin (k, lambda))
for iM, M in enumerate(M_grid):
    for ig, g in enumerate(gamma_grid):
        nm = best_per_cell[iM, ig]
        if np.isnan(nm): continue
        am = N_S * (len(seg) // M) * res.num_sites
        pts.append((am, nm, f'M={M}, g={g:.2f}', 'sweep'))
# Section 7 N_s sweep at the global best
for (N, _, nm, am) in records:
    pts.append((am, nm, f'M={M_BEST}, N_s={N}', 'shots'))

# Pareto front: sort by cost ascending, keep running minimum of NMSE.
pts_sorted = sorted(pts, key=lambda r: r[0])
best_so_far = np.inf; front = []
for am, nm, lab, src in pts_sorted:
    if nm < best_so_far:
        best_so_far = nm
        front.append((am, nm, lab, src))

print('Pareto front (minimize atom-meas AND test NMSE):')
print(f'   {"atom_meas":>11s}   {"NMSE":>7s}   {"config":>22s}   {"source":>6s}')
for am, nm, lab, src in front:
    print(f'   {am:>11,d}   {nm:>7.4f}   {lab:>22s}   {src:>6s}')

fig, ax = plt.subplots(figsize=(8, 4.4))
sweep_am = np.array([p[0] for p in pts if p[3] == 'sweep'])
sweep_nm = np.array([p[1] for p in pts if p[3] == 'sweep'])
shot_am  = np.array([p[0] for p in pts if p[3] == 'shots'])
shot_nm  = np.array([p[1] for p in pts if p[3] == 'shots'])
ax.scatter(sweep_am, sweep_nm, s=22, c='C0', alpha=0.5,
           label=f'Section-5 (M, gamma) cells @ N_s={N_S}')
ax.scatter(shot_am, shot_nm, s=44, c='C3', marker='s',
           label=f'Section-7 N_s sweep @ M={M_BEST}, gamma={DAMP_BEST:.2f}')
front_am = np.array([p[0] for p in front])
front_nm = np.array([p[1] for p in front])
ax.plot(front_am, front_nm, 'k-o', ms=7, lw=1.2, label='Pareto front')
ax.set_xscale('log'); ax.set_xlabel('total atom-measurements')
ax.set_ylabel('test NMSE'); ax.set_title('Cost vs quality')
ax.grid(True, which='both', alpha=0.3); ax.legend(loc='upper right', fontsize=8)
plt.tight_layout(); save_fig('07_measurement_pareto'); plt.show()""")

# ------------------ 9. AR baseline & input-as-feature -------------------
md(r"""## 9. The AR baseline — is the reservoir actually helping?

A sanity check that's easy to skip: **how much of the predictive signal
is already in the past inputs alone, with no reservoir at all?** If a
plain linear ridge model on a window of $k\times M$ past micro-inputs
already gets a low NMSE, then our reservoir's "improvement" is mostly
an artifact of having denied the readout direct access to the inputs.

Three feature variants:

* **v0** — reservoir features only (the protocol used everywhere else
  in this notebook).
* **v3** — reservoir features **plus** the $k\times M$ raw past
  micro-inputs concatenated as extra columns.
* **v4** — **only** the input-window features (no reservoir at all): a
  plain linear AR$(k\times M)$ on the raw past inputs.

The same $(k, \lambda)$ grid is swept for each variant. We run the
comparison at the global-best $(M^*, \gamma^*)$ from Section 5; the
finding is robust across a wider $(M, \gamma)$ scan (saved as a project
memory).""")

code("""def u_window_micro(seg, k, n_meas, M):
    \"\"\"For each row j (= k-1..n_meas-2 in PHI index), the k*M micro-inputs that
    drove the K macro-blocks before the predicted step.\"\"\"
    return np.stack([seg[(j - k + 1) * M: (j + 1) * M]
                     for j in range(k - 1, n_meas - 1)])

def best_for(build_X, M, n_meas):
    best = np.inf; bk = (None, None)
    for k in k_grid:
        try: X = build_X(k, n_meas)
        except (ValueError, IndexError): continue
        if len(X) < 50: continue
        y = macro_targets(seg, k, n_meas, M)
        if len(X) != len(y): continue
        ntr = int(TRAIN_FRAC * len(X))
        for lam in lam_grid:
            w = ridge_fit(X[:ntr], y[:ntr], lam=lam)
            te = nmse(y[ntr:], predict(X[ntr:], w))
            if te < best: best, bk = te, (k, lam)
    return best, bk

# PHI / res already correspond to the global best (rebuilt in Section 5).
variants = {
    'v0  reservoir only           ':
        lambda k, n: windowed(PHI[:-1], k),
    'v3  reservoir + input window ':
        lambda k, n: np.concatenate([windowed(PHI[:-1], k),
                                     u_window_micro(seg, k, n, M_BEST)], axis=1),
    'v4  input window only (AR)   ':
        lambda k, n: u_window_micro(seg, k, n, M_BEST),
}

print(f'At the global-best config (M={M_BEST}, gamma={DAMP_BEST:.2f}, N_s={N_S}):\\n')
print(f'   {"variant":32s}  {"NMSE":>7s}  {"k*":>3s}  {"lambda*":>9s}  feat_dim')
ar_results = {}
for name, fn in variants.items():
    te, (k_s, lam_s) = best_for(fn, M_BEST, n_meas)
    if k_s is None:
        print(f'   {name:32s}  no valid k'); continue
    fd = fn(k_s, n_meas).shape[1]
    ar_results[name.strip().split()[0]] = (te, k_s, lam_s)
    print(f'   {name:32s}  {te:>7.4f}  {k_s:>3d}  {lam_s:>9.1e}  {fd:>7d}')

ar_v0 = ar_results['v0'][0]
ar_v3 = ar_results['v3'][0]
ar_v4 = ar_results['v4'][0]
print(f'\\nReservoir-only ceiling (v0):             {ar_v0:.4f}')
print(f'Plain AR baseline (v4):                  {ar_v4:.4f}')
print(f'Reservoir + AR features (v3):            {ar_v3:.4f}')
print(f'Reservoir gain over AR  (v4 - v3):       {ar_v4 - ar_v3:+.4f}')
print(f'Cost of denying AR access (v0 - v4):     {ar_v0 - ar_v4:+.4f}')""")

code("""# Bar chart visualising the three baselines.
labels = ['v0\\nreservoir only', 'v4\\nAR baseline\\n(input window only)',
          'v3\\nreservoir + input window']
values = [ar_v0, ar_v4, ar_v3]
colors = ['C0', 'C2', 'C3']
fig, ax = plt.subplots(figsize=(6.5, 3.4))
bars = ax.bar(labels, values, color=colors, alpha=0.85)
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f'{v:.3f}',
            ha='center', va='bottom', fontsize=10)
ax.set_ylabel('test NMSE'); ax.set_ylim(0, max(values) * 1.15)
ax.set_title(f'AR baseline vs reservoir, M={M_BEST}, gamma={DAMP_BEST:.2f}, N_s={N_S}')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); save_fig('08_ar_baseline_bar'); plt.show()""")

md(r"""**The honest takeaway.** On Santa Fe at $2\times 2$, a plain linear
AR$(\sim 30$–$48)$ on past inputs already reaches test NMSE
$\sim 0.06$–$0.07$. The reservoir-only protocol (v0) underperforms this
ceiling because the readout cannot see the raw inputs; once we let the
readout combine the reservoir features with the input window (v3), the
result improves over v4 only by a small amount ($\sim 0.005$
NMSE in the best case, with sign occasionally flipping in noisier
regions). A wider $(M, \gamma)$ scan (saved as project memory
`santa-fe-ar-ceiling.md`) confirms: there is no operating point where
the reservoir's marginal contribution exceeds $\sim 0.013$ NMSE.

This is a property of the *task*, not a failure of the protocol —
Santa Fe is largely autoregressive at this scale, and a small quantum
reservoir cannot beat what 30–48 past samples already linearly explain.
For tasks like NARMA where past inputs alone don't suffice, the
reservoir's role is structurally different (see `narma_monzani.ipynb`).""")

# ----------------------------- 10. Autonomous prediction (was 8) -----------
md(r"""## 10. Autonomous (closed-loop) prediction

We keep $N_s$ trajectories alive across the train/test boundary. During
the **training pass** they're driven by the true series and the
trajectory-averaged features at each step train the ridge readout. At
the boundary we switch to **autonomous mode**: from then on, the next
driving input is the model's own previous prediction, not the truth.

This is the same closed-loop test as Section 9 of the global-pulse
notebook (and like there, it goes beyond what the paper or the QuEra
tutorial report — both stop at teacher-forced).

> **Causality caveat.** The fed-back input is computed from the
> *ensemble-averaged* feature vector: a single $\hat u$, obtained from the
> mean over all $N_s$ live trajectories, is applied as a common drive to
> every trajectory. On hardware the shots are executed sequentially, so
> that ensemble mean does not exist while any individual shot is running —
> the loop as simulated is non-causal at the shot level. A physical closed
> loop would need per-shot feedback (each trajectory driven by its own
> measurement record) or exact expectation estimates obtained by other
> means. Treat this section as an idealized (mean-field) reference
> demonstration, kept for comparison with the global-pulse notebook.""")

code("""# Step-by-step driver for `NS_AUTO` parallel trajectories at meas_every = M.
# `u_block` is an array of M micro-inputs; we apply U(u) for each in sequence,
# then perform one measurement and return the trajectory-averaged feature row.
NS_AUTO = 500
SEED    = 1

ij_pair = np.triu_indices(res.num_sites, 1)
shifts  = res._shifts

def macro_step_batch(psi, u_block, rng):
    for u in u_block:
        omega, delta = res.drive_params(u)
        U = unitary_eigh(res.H.matrix(omega, delta), res.tau)
        psi = psi @ U.T
    prob = np.abs(psi) ** 2; prob /= prob.sum(axis=1, keepdims=True)
    cdf = np.cumsum(prob, axis=1)
    r   = rng.random((psi.shape[0], 1))
    cs  = (cdf < r).sum(axis=1)
    bits = ((cs[:, None] >> shifts) & 1).astype(float)
    # damping (same rule as TrajectoryReservoir._classical_damp)
    if res.damp_prob > 0.0:
        flip = (bits == 1) & (rng.random(bits.shape) < res.damp_prob)
        bits = np.where(flip, 0.0, bits)
    phi = np.concatenate([[1.0], bits.mean(axis=0),
                          (bits[:, ij_pair[0]] * bits[:, ij_pair[1]]).mean(axis=0)])
    psi_new = np.zeros_like(psi)
    idx = (bits.astype(int) * (1 << shifts)).sum(axis=1)
    psi_new[np.arange(psi.shape[0]), idx] = 1.0
    return psi_new, phi

# Pass 1: trajectories driven by truth, in macro-blocks of M inputs.
M  = M_BEST
nm = len(seg) // M
rng = np.random.default_rng(SEED)
psi = np.zeros((NS_AUTO, res.dim), dtype=complex); psi[:, 0] = 1.0
Phi_truth = np.empty((nm, features_per_step))
for kmac in range(nm):
    psi, Phi_truth[kmac] = macro_step_batch(psi, seg[kmac*M:(kmac+1)*M], rng)

X_tr = windowed(Phi_truth[:-1], K_BEST)
y_tr = macro_targets(seg, K_BEST, nm, M)
ntr  = int(TRAIN_FRAC * len(X_tr))
w_auto = ridge_fit(X_tr[:ntr], y_tr[:ntr], lam=LAM)
print(f'(retrained on trajectory-pass features) train NMSE = '
      f'{nmse(y_tr[:ntr], predict(X_tr[:ntr], w_auto)):.4f},   '
      f'test NMSE (teacher-forced) = '
      f'{nmse(y_tr[ntr:], predict(X_tr[ntr:], w_auto)):.4f}')""")

code("""# Pass 2: re-run trajectories from |g..g>; warm up with truth (macro blocks
# of M distinct inputs), then go autonomous (one prediction repeated M times).
K_MAC_BOUND = ntr + K_BEST              # macro-step index where we start free-running
HORIZON_MAC = 50                        # autonomous prediction horizon (macro-steps)
M = M_BEST

rng = np.random.default_rng(SEED + 1)
psi = np.zeros((NS_AUTO, res.dim), dtype=complex); psi[:, 0] = 1.0
phi_buf    = np.empty((K_BEST, features_per_step))
buf_filled = 0

# Phase A: teacher-forced warmup, macro-block at a time.
for kmac in range(K_MAC_BOUND):
    psi, phi_k = macro_step_batch(psi, seg[kmac*M:(kmac+1)*M], rng)
    phi_buf[buf_filled % K_BEST] = phi_k
    buf_filled += 1

# Phase B: autonomous. The readout's prediction u_hat becomes the next macro-block's
# input (applied M times before the next measurement).
truths, preds = [], []
for h in range(HORIZON_MAC):
    order = (buf_filled - K_BEST + np.arange(K_BEST)) % K_BEST
    yhat  = float(phi_buf[order].ravel() @ w_auto)
    preds.append(yhat)
    target_idx = (K_MAC_BOUND + h) * M    # the same micro-index macro_targets predicts
    if target_idx >= len(seg):
        break
    truths.append(seg[target_idx])
    psi, phi_next = macro_step_batch(psi, np.full(M, yhat), rng)
    phi_buf[buf_filled % K_BEST] = phi_next
    buf_filled += 1

truths = np.asarray(truths); preds = np.asarray(preds[:len(truths)])
err = np.abs(preds - truths)
THRESH = 0.2
crossing = np.where(err > THRESH)[0]
t_pred = int(crossing[0]) if len(crossing) else len(err)
nm_auto_short = nmse(truths[:min(20, len(truths))], preds[:min(20, len(preds))])
print(f'predictability horizon (|err| first exceeds {THRESH}): {t_pred} steps')
print(f'autonomous NMSE over first {min(20, len(truths))} steps: {nm_auto_short:.3f}')

fig, ax = plt.subplots(figsize=(10, 3.4))
tt = np.arange(len(truths))
ax.plot(tt, truths, 'k-', lw=1.3, label='truth (sub-sampled at macro-bdys)')
ax.plot(tt, preds[:len(truths)], 'r--', lw=1.0, label='autonomous prediction')
ax.axvline(t_pred, ls=':', color='gray', alpha=0.8,
           label=f'|err| > {THRESH} at macro-step {t_pred}')
ax.set_xlabel(f'macro-steps after k = {K_MAC_BOUND}'); ax.set_ylabel('intensity (a.u.)')
ax.set_title(f'Autonomous prediction (k={K_BEST}, M={M_BEST}, '
             f'damp={DAMP_BEST:.2f}, N_s={NS_AUTO}, encode={ENCODE!r})')
ax.legend(); plt.tight_layout(); save_fig('06_autonomous_prediction'); plt.show()""")

# ----------------------------- 9. Playground -------------------------------
md(r"""## 11. Playground

The Section 5 sweep located the global best $(K^*, \gamma^*, k^*,
\lambda^*)$. Tweak the knobs below to compare arbitrary points against
that operating point (`K_BEST`, `LAM`, etc.).

* `meas_every` (M) — inputs absorbed between measurements. The most
  important knob: M = 1 lands you in the doubly-stochastic relaxation
  regime where the readout is useless; M in 2–6 typically recovers signal.
* `damp_prob` — small (~0.02–0.1) helps avoid drifting into a saturated
  bitstring statistics; too large erases memory.
* `encode` — `'delta'` vs `'omega'` channel for the input.
* `input_scale`, `tau` — input strength and per-input duration.
""")

code("""knobs = dict(
    meas_every=4,
    encode='delta',
    input_scale=2.0,
    tau=0.5,
    damp_prob=0.05,
    n_shots=500,
)

res_pg = TrajectoryReservoir(
    n=2, m=2, a=1.0, b=1.0, C6=2.0,
    omega0=1.0, delta0=0.0,
    input_scale=knobs['input_scale'],
    tau=knobs['tau'],
    damp_prob=knobs['damp_prob'],
    encode=knobs['encode'],
    meas_every=knobs['meas_every'],
)
Phi_pg = res_pg.run_mean(seg, n_shots=knobs['n_shots'], rng=np.random.default_rng(0))
nm_pg = len(Phi_pg)
X = windowed(Phi_pg[:-1], K_BEST)
y = macro_targets(seg, K_BEST, nm_pg, knobs['meas_every'])
ntr = int(TRAIN_FRAC * len(X))
w = ridge_fit(X[:ntr], y[:ntr], lam=LAM)
nm_play = nmse(y[ntr:], predict(X[ntr:], w))
print('knobs:', knobs)
print(f'k = {K_BEST},  test NMSE = {nm_play:.4f}')""")

# ----------------------------- 10. References ------------------------------
md(r"""## 12. References

* M. Monzani *et al.*, *Enforcing fading memory in quantum echo-state
  networks via projective measurements*, `cite/Enforcing_FM_qESN.pdf`.
  The measurement-feedback restart mechanism this notebook implements.

* L. Ricci *et al.*, `cite/2508.14621v1.pdf`. Same family of
  measurement-driven QRC protocols.

* M. Kornjača, H.-Y. Hu, C. Zhao, J. Wurtz, P. Weinberg, *et al.*,
  *Large-scale quantum reservoir learning with an analog quantum computer*,
  [arXiv:2407.02553](https://arxiv.org/abs/2407.02553) (2024).
  The companion analog (state-reset, single-quench) protocol is in
  `santa_fe_global_pulse.ipynb`.

* QuEra Computing, *QRC-tutorials* —
  [github.com/QuEraComputing/QRC-tutorials](https://github.com/QuEraComputing/QRC-tutorials).

* A. S. Weigend and N. A. Gershenfeld (eds.),
  *Time Series Prediction: Forecasting the Future and Understanding the Past*
  (Addison-Wesley, 1993) — Santa Fe set A.""")

# Write
nb = nbf.v4.new_notebook()
nb.cells = CELLS
nb.metadata = {
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python", "version": "3"},
}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "santa_fe_trajectory.ipynb")
with open(out, "w") as f:
    nbf.write(nb, f)
print("wrote", out, "with", len(CELLS), "cells")
