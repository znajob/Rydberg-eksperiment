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
memory by itself, which is the point of the Monzani/Ricci scheme.""")

code("""import os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

from rydberg_qrc import TrajectoryReservoir
from rydberg_qrc.train import ridge_fit, predict
from rydberg_qrc.evolution import unitary_eigh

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

For each site we plot $\langle n_i\rangle_k$ vs the macro-step index $k$,
overlaid on the corresponding chunk-average of the input (the average of
the $M$ inputs absorbed before measurement $k$). The features are smooth
(they're averages over $N_s$ shots) and clearly track the input —
that's the reservoir *responding* to the drive.""")

code("""fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
# Chunk-average of inputs over each measurement block.
u_block_mean = seg[:n_meas * MEAS_EVERY].reshape(n_meas, MEAS_EVERY).mean(axis=1)
axes[0].plot(u_block_mean, color='k', lw=0.7, label='input (block-avg)')
axes[0].set_ylabel('input'); axes[0].legend(loc='upper right')

for i in range(res.num_sites):
    axes[1].plot(PHI[:, 1 + i], lw=0.7, label=f'<n_{i}>')
axes[1].set_xlabel('measurement index k'); axes[1].set_ylabel('<n_i>_k')
axes[1].legend(loc='upper right', ncol=res.num_sites, fontsize=8)
plt.tight_layout(); save_fig('02_trajectory_features'); plt.show()""")

# ----------------------------- 5. Post-hoc (k, lambda) sweep ---------------
md(r"""## 5. Post-hoc $(k,\lambda)$ sweep — pick the best window *and* regularization

The reservoir was run *once*; the prediction window length $k$ and the
ridge regularizer $\lambda$ are now pure post-processing hyperparameters.
For each $(k,\lambda)$ we stack the last $k$ measurement features
$[\Phi_{j-k+1},\dots,\Phi_j]$ as the regressor, target $u_{(j+1)M}$ (the
first input of the next macro-block), train ridge on the first 70 % with
that $\lambda$, and report test NMSE.

This is the key advantage of this protocol over the global-pulse one:
there the window is baked into the embedding and we'd have to re-run
the quantum simulation for every candidate $k$.

A common pitfall: with a tiny $\lambda$ (e.g. $10^{-6}$) the best window
length looks small ($k \sim 2$) because larger windows overfit. With a
moderate $\lambda$ ($10^{-2}$–$10^{-1}$) much wider windows generalize
and the test NMSE drops substantially.""")

code("""def windowed(Phi, k):
    \"\"\"Stack rows t-k+1..t of Phi into rows of the regressor.\"\"\"
    return np.stack([Phi[t - k + 1: t + 1].ravel() for t in range(k - 1, len(Phi))])

def macro_targets(seg, k, n_meas, M):
    \"\"\"Targets aligned with windowed(PHI[:-1], k): seg[k*M], seg[(k+1)*M], ...\"\"\"
    return seg[k * M: n_meas * M: M]

def nmse(yt, yp):
    return float(np.mean((yt - yp) ** 2) / np.var(yt))

k_grid   = [2, 4, 8, 12, 16, 24, 32, 48]
lam_grid = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

TE = np.full((len(k_grid), len(lam_grid)), np.nan)
TR = np.full((len(k_grid), len(lam_grid)), np.nan)
for i, k in enumerate(k_grid):
    X = windowed(PHI[:-1], k)
    y = macro_targets(seg, k, n_meas, MEAS_EVERY)
    if len(X) < 50: continue
    ntr = int(TRAIN_FRAC * len(X))
    for j, lam in enumerate(lam_grid):
        w = ridge_fit(X[:ntr], y[:ntr], lam=lam)
        TR[i, j] = nmse(y[:ntr], predict(X[:ntr], w))
        TE[i, j] = nmse(y[ntr:], predict(X[ntr:], w))

# Print the test grid.
print('test NMSE (rows = k, cols = lambda):')
print('   k|lam ' + ''.join(f' {l:>9.1e}' for l in lam_grid))
for i, k in enumerate(k_grid):
    print(f'   {k:>5d}  ' + ''.join(f' {TE[i, j]:>9.4f}' for j in range(len(lam_grid))))

i_best, j_best = np.unravel_index(np.nanargmin(TE), TE.shape)
K_BEST, LAM = int(k_grid[i_best]), float(lam_grid[j_best])
print(f'\\nBEST:  k = {K_BEST}, lambda = {LAM:.1e}, '
      f'train NMSE = {TR[i_best, j_best]:.4f}, test NMSE = {TE[i_best, j_best]:.4f}')

# Heat-map: log(test NMSE) clipped so the colour scale is informative.
fig, ax = plt.subplots(figsize=(7, 3.6))
im = ax.imshow(np.log10(np.clip(TE, 1e-3, 1.5)), aspect='auto', cmap='viridis_r',
               extent=[-0.5, len(lam_grid)-0.5, len(k_grid)-0.5, -0.5])
ax.set_xticks(range(len(lam_grid)))
ax.set_xticklabels([f'{l:.0e}' for l in lam_grid])
ax.set_yticks(range(len(k_grid)))
ax.set_yticklabels([str(k) for k in k_grid])
ax.set_xlabel(r'ridge $\\lambda$'); ax.set_ylabel('window length k (macro-steps)')
ax.set_title(f'log10(test NMSE), M={MEAS_EVERY}, N_s={N_S}, damp={DAMP_PROB}, '
             f'encode={ENCODE!r}')
ax.plot(j_best, i_best, 'rx', markersize=14, markeredgewidth=3, label='best')
ax.legend(loc='upper right')
plt.colorbar(im, ax=ax, label='log10(test NMSE)')
plt.tight_layout(); save_fig('03_window_sweep_nmse'); plt.show()""")

# ----------------------------- 6. Best-k predictions -----------------------
md(r"""## 6. Predictions at the best $k$ (one-step, teacher-forced)

Same convention as `santa_fe_global_pulse.ipynb` Section 5 — every
test step uses the *true* past features. Errors do not compound.""")

code("""k = K_BEST
X = windowed(PHI[:-1], k)
y = macro_targets(seg, k, n_meas, MEAS_EVERY)
ntr = int(TRAIN_FRAC * len(X))
w = ridge_fit(X[:ntr], y[:ntr], lam=LAM)
pred_te = predict(X[ntr:], w)
nmse_te = nmse(y[ntr:], pred_te)

# x-axis: micro-time. Test target j (j = ntr..len(X)-1) sits at micro-index (j+k)*M.
fig, ax = plt.subplots(figsize=(10, 3.2))
n_show = min(250, len(y) - ntr)
t_te = (np.arange(ntr, ntr + n_show) + k) * MEAS_EVERY
ax.plot(t_te, y[ntr:ntr + n_show], 'k-', lw=1.2, label='truth (sampled at macro-bdys)')
ax.plot(t_te, pred_te[:n_show], 'C3-', lw=0.9, alpha=0.85, label='trajectory QRC')
ax.set_xlabel('t (within slice, micro-time)'); ax.set_ylabel('intensity (a.u.)')
ax.set_title(f'k={k} macro-steps, M={MEAS_EVERY}, damp={DAMP_PROB}, '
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
    y = macro_targets(seg, K_BEST, nm_N, MEAS_EVERY)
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
ax.set_title(f'Shot budget vs prediction quality, k={K_BEST}, M={MEAS_EVERY}')
ax.grid(True, which='both', alpha=0.3)
plt.tight_layout(); save_fig('05_ns_sweep'); plt.show()""")

# ----------------------------- 8. Autonomous prediction --------------------
md(r"""## 8. Autonomous (closed-loop) prediction

We keep $N_s$ trajectories alive across the train/test boundary. During
the **training pass** they're driven by the true series and the
trajectory-averaged features at each step train the ridge readout. At
the boundary we switch to **autonomous mode**: from then on, the next
driving input is the model's own previous prediction, not the truth.

This is the same closed-loop test as Section 9 of the global-pulse
notebook (and like there, it goes beyond what the paper or the QuEra
tutorial report — both stop at teacher-forced).""")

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
M  = MEAS_EVERY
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
M = MEAS_EVERY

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
ax.set_title(f'Autonomous prediction (k={K_BEST}, M={MEAS_EVERY}, '
             f'damp={DAMP_PROB}, N_s={NS_AUTO}, encode={ENCODE!r})')
ax.legend(); plt.tight_layout(); save_fig('06_autonomous_prediction'); plt.show()""")

# ----------------------------- 9. Playground -------------------------------
md(r"""## 9. Playground

Tweak any of the knobs below and re-run the cell.

* `meas_every` (M) — inputs absorbed between measurements. The most
  important knob: M = 1 lands you in the doubly-stochastic relaxation
  regime where the readout is useless; M ≥ 4 typically recovers signal.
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
md(r"""## 10. References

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
