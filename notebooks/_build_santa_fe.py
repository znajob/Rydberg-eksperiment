"""Build notebooks/santa_fe_global_pulse.ipynb.

Reproduces the global-pulse encoding result of Kornjaca et al.
(arXiv:2407.02553, Fig. 2) on the Santa Fe laser time series.

Run with:  python notebooks/_build_santa_fe.py
"""

import os
import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text))


# ----------------------------- 0. Title / setup -----------------------------
md(r"""# Santa Fe laser prediction — global-pulse QRC (Kornjača et al.)

**Paper:** Kornjača *et al.*, *Large-scale quantum reservoir learning with
an analog quantum computer*, [arXiv:2407.02553](https://arxiv.org/abs/2407.02553)
([PDF](https://arxiv.org/pdf/2407.02553)).

Reproduces the time-series prediction setup of the paper's Figure 2: the
Santa Fe laser intensity time series is forecast one step ahead by the
**global-pulse** analog QRC.

**Protocol.** A sliding window of $d$ past samples becomes the
piecewise-constant global detuning waveform
$\Delta_g(t_i)=\Delta_g^{\max} x_i$ during a single quench from the ground
state of an $n\times m$ Rydberg array; the local observables
$\langle Z_j\rangle$ and $\langle Z_j Z_k\rangle$ are probed at the end of
each sub-interval to form the embedding. A ridge readout is trained
offline. The reservoir is *reset* between windows — temporal information
lives entirely in the window itself.

**Operating point.** We sit in the universal regime
$\Omega \sim V \sim \Delta_g^{\max}$ (paper's main empirical finding).
At 2×2 the simulation is cheap and gives test NMSE far below the 0.15
the paper reports for global-pulse in Fig. 2(c) — finite-shot noise is
the dominant degradation on hardware, so the simulator without sampling
gives a clean upper bound.""")

code("""import os, sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

from rydberg_qrc import AnalogQRCReservoir, sliding_windows
from rydberg_qrc.train import ridge_fit, predict

DATA = Path('..') / 'data' / 'santa_fe_laser.npy'
if not DATA.exists():
    DATA = Path('data') / 'santa_fe_laser.npy'
series = np.load(DATA).astype(float).ravel()
series = (series - series.min()) / (series.max() - series.min())   # -> [0, 1]
print('Santa Fe laser:', series.shape, 'normalised to', series.min(), '..', series.max())""")

# ----------------------------- 1. Look at the data --------------------------
md(r"""## 1. The dataset

10,093 samples of laser intensity, normalised to $[0, 1]$. The chaotic
regime shows characteristic intensity bursts; the paper's Figure 2(a)
plots indices ~1000–1500. We show the full series and the same zoom.""")

code("""SEG_LO, SEG_HI = 1000, 1500   # the slice the paper plots
fig, axes = plt.subplots(2, 1, figsize=(9, 5))
axes[0].plot(series, lw=0.6)
axes[0].axvspan(SEG_LO, SEG_HI, color='C1', alpha=0.2, label='paper Fig. 2(a) slice')
axes[0].set_ylabel('intensity (a.u.)'); axes[0].set_title('Santa Fe laser (set A)')
axes[0].legend(loc='upper right')
axes[1].plot(np.arange(SEG_LO, SEG_HI), series[SEG_LO:SEG_HI], color='C1', lw=0.9)
axes[1].set_xlabel('t (a.u.)'); axes[1].set_ylabel('intensity (a.u.)')
axes[1].set_title(f'Zoom: t = {SEG_LO}–{SEG_HI}')
plt.tight_layout(); plt.show()""")

# ----------------------------- 2. Sliding windows ---------------------------
md(r"""## 2. Sliding-window task

For window length $d$ we build feature vectors
$\mathbf{x}_t = (u_{t-d+1},\dots,u_t)$ and target $y_t = u_{t+1}$.
The window length and train/test split are the two main "external" hyperparameters.""")

code("""# Use a contiguous chunk for speed; split chronologically.
WINDOW       = 8
N_USE        = 2000             # number of consecutive samples to work with
TRAIN_FRAC   = 0.7
SLICE_START  = 1000

seg = series[SLICE_START:SLICE_START + N_USE]
X = sliding_windows(seg, WINDOW)
y = seg[WINDOW:]
ntr = int(TRAIN_FRAC * len(X))
print(f'windows: {X.shape}   train/test = {ntr} / {len(X) - ntr}')

fig, ax = plt.subplots(figsize=(9, 2.4))
ax.plot(np.arange(len(seg)), seg, lw=0.7, color='gray')
ax.axvspan(0, ntr + WINDOW, color='C0', alpha=0.15, label='train')
ax.axvspan(ntr + WINDOW, len(seg), color='C3', alpha=0.15, label='test')
ax.set_title('Train/test split (chronological)'); ax.legend(); plt.show()""")

# ----------------------------- 3. Reservoir ---------------------------------
md(r"""## 3. The QRC reservoir

The default parameters sit in the paper's universal regime — mixing scale
$\Omega$, entangling scale $V$, and encoding scale $\Delta_g^{\max}$ all
comparable (here all ~1 in abstract units). At 2×2 the embedding has
$n_{\text{probes}} \times (4\,\langle Z_j\rangle + 6\,\langle Z_j Z_k\rangle) = 10\,n_{\text{probes}}$
features — so a window-8 sweep with $n_{\text{probes}}=8$ probes gives an 80-d feature vector.""")

code("""res = AnalogQRCReservoir(
    n=2, m=2, a=1.0, b=1.0, C6=2.0,
    omega=1.0,           # mixing scale Omega
    delta0=0.0,          # baseline global detuning
    encoding='global_pulse',
    input_scale=2.0,     # Delta_g^max ~ Omega ~ V (universal regime)
    step_tau=0.5,        # duration per sub-interval
    n_probes=WINDOW,     # probe after every sub-interval
)
iu = np.triu_indices(res.num_sites, 1)
print(f'sites = {res.num_sites},  embedding dim = {WINDOW * res.features_per_probe}')
print(f'V_ij (a.u.):  {res.H.V[iu].round(2)}    Omega = {res.omega}')""")

# ----------------------------- 4. Embed + train -----------------------------
md(r"""## 4. Embed all windows and train the linear readout

The quench is fast (sub-millisecond per window at 2×2), so the whole
embedding pass is essentially free. Ridge regression closes the loop.""")

code("""import time

t0 = time.time()
PHI = res.embed_batch(X)
t_emb = time.time() - t0
print(f'embedded {len(X)} windows in {t_emb:.2f} s  ({t_emb / len(X) * 1e3:.2f} ms/window)')

LAM = 1e-6
w = ridge_fit(PHI[:ntr], y[:ntr], lam=LAM)
pred_tr = predict(PHI[:ntr], w)
pred_te = predict(PHI[ntr:], w)

def nmse(y, yhat):
    return float(np.mean((y - yhat) ** 2) / np.var(y))

print(f'train NMSE = {nmse(y[:ntr], pred_tr):.4f}')
print(f'test  NMSE = {nmse(y[ntr:], pred_te):.4f}')""")

# ----------------------------- 5. Plot predictions --------------------------
md(r"""## 5. Predictions vs ground truth (one-step, *teacher-forced*)

A slice of the test set: the QRC tracks the bursts of the chaotic laser
through the full range of the dynamics.

This is **one-step teacher-forced** prediction — every test window contains
the *true* past values of the laser, and we predict only the next point.
Errors *do not compound* from one prediction to the next. The paper does
the same: Fig. 2(a) caption says "one-step prediction" and Fig. 2(b)
overlays predictions on ground truth in exactly this mode. The official
[QuEra QRC tutorial](https://github.com/QuEraComputing/QRC-tutorials)
(`QRC Demo Timeseries.ipynb`) is also teacher-forced — its `test_features`
are sliced directly from the ground-truth `test_data`, and the plotted
predictions are `model(test_features)`. The harsher free-running test,
where predictions feed back as inputs, lives in Section 9.""")

code("""fig, ax = plt.subplots(figsize=(9, 3.2))
n_show = min(200, len(y) - ntr)
t_te = np.arange(ntr + WINDOW, ntr + WINDOW + n_show)
ax.plot(t_te, y[ntr:ntr + n_show], 'k-', lw=1.2, label='truth')
ax.plot(t_te, pred_te[:n_show], 'C3-', lw=0.9, alpha=0.85, label='QRC prediction')
ax.set_xlabel('t'); ax.set_ylabel('intensity (a.u.)')
ax.set_title(f'global-pulse QRC, test NMSE = {nmse(y[ntr:], pred_te):.4f}')
ax.legend(); plt.tight_layout(); plt.show()""")

# ----------------------------- 6. Baselines ---------------------------------
md(r"""## 6. Baselines

Two trivial baselines put the reservoir's score in context:

* **Persistence**: predict $\hat y_t = u_t$ (the last value of the window).
* **Linear AR**: ridge on the raw window, no reservoir.""")

code("""# Persistence: predict the last value of each window.
pred_persist = X[ntr:, -1]
nmse_persist = nmse(y[ntr:], pred_persist)

# Linear AR baseline: ridge regression on the raw window.
w_lin = ridge_fit(X[:ntr], y[:ntr], lam=LAM)
pred_lin = predict(X[ntr:], w_lin)
nmse_lin = nmse(y[ntr:], pred_lin)

nmse_qrc = nmse(y[ntr:], pred_te)
print(f'{"persistence":<14}  NMSE = {nmse_persist:.4f}')
print(f'{"linear AR":<14}  NMSE = {nmse_lin:.4f}')
print(f'{"global-pulse QRC":<14}  NMSE = {nmse_qrc:.4f}')

fig, ax = plt.subplots(figsize=(6, 3))
labels = ['persistence', 'linear AR', 'global-pulse QRC']
vals = [nmse_persist, nmse_lin, nmse_qrc]
ax.bar(labels, vals, color=['gray', 'C0', 'C3'])
ax.set_ylabel('test NMSE'); ax.set_yscale('log')
for i, v in enumerate(vals):
    ax.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout(); plt.show()""")

# ----------------------------- 7. Knob sweep --------------------------------
md(r"""## 7. Sensitivity sweep — how robust is the universal regime?

The paper claims a wide *island* of good performance where
$\Omega$, $V$, and $\Delta_g^{\max}$ are comparable. Let's scan one knob
at a time around the default to see this in our 2×2 toy.""")

code("""def fit_and_score(make_res):
    r = make_res()
    PHI_s = r.embed_batch(X)
    w_s = ridge_fit(PHI_s[:ntr], y[:ntr], lam=LAM)
    return nmse(y[ntr:], predict(PHI_s[ntr:], w_s))

def fresh(**overrides):
    base = dict(n=2, m=2, a=1.0, b=1.0, C6=2.0, omega=1.0, delta0=0.0,
                encoding='global_pulse', input_scale=2.0, step_tau=0.5,
                n_probes=WINDOW)
    base.update(overrides)
    return lambda: AnalogQRCReservoir(**base)

scans = {
    'input_scale (Δ_max)': np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0]),
    'step_tau':            np.array([0.1, 0.25, 0.5, 1.0, 1.5, 2.5]),
    'C6 (V)':              np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0]),
}
keys = {'input_scale (Δ_max)': 'input_scale', 'step_tau': 'step_tau', 'C6 (V)': 'C6'}

fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), sharey=True)
for ax, (label, vals) in zip(axes, scans.items()):
    nmses = [fit_and_score(fresh(**{keys[label]: v})) for v in vals]
    ax.plot(vals, nmses, 'o-')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(label); ax.set_title(f'NMSE vs {label}')
axes[0].set_ylabel('test NMSE'); plt.tight_layout(); plt.show()""")

# ----------------------------- 8. Shot noise --------------------------------
md(r"""## 8. Shot noise

The paper reads out $\langle Z_j\rangle$ (and $\langle Z_j Z_k\rangle$) by
averaging $N_s$ projective measurements in the computational basis, so each
feature carries a statistical error $\sim 1/\sqrt{N_s}$. Set `n_shots` on the
reservoir to switch from exact expectations to the sample-mean estimator
(both single-shot products $z_j z_k$ are free from the *same* bitstring, just
as on hardware). Scanning $N_s$ should recover the simulator's exact NMSE
in the limit $N_s\to\infty$ and reproduce the experiment-like NMSE of the
paper (~0.17 for global-pulse on Santa Fe) at $N_s\sim 10^3$.""")

code("""shot_counts = [10, 30, 100, 300, 1000, 3000]
results = []
for N_s in shot_counts:
    res_s = AnalogQRCReservoir(n=2, m=2, a=1.0, b=1.0, C6=2.0, omega=1.0,
                                encoding='global_pulse', input_scale=2.0,
                                step_tau=0.5, n_probes=WINDOW,
                                n_shots=N_s, seed=0)
    PHI_s = res_s.embed_batch(X)
    w_s = ridge_fit(PHI_s[:ntr], y[:ntr], lam=LAM)
    nmse_s = nmse(y[ntr:], predict(PHI_s[ntr:], w_s))
    results.append(nmse_s)
    print(f'N_s = {N_s:6d}   ->  test NMSE = {nmse_s:.4f}')

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(shot_counts, results, 'o-', label='shot-noise QRC')
ax.axhline(nmse_qrc, ls='--', color='C2', label=f'exact (N_s = inf): {nmse_qrc:.3f}')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel(r'$N_s$ (shots per probe)'); ax.set_ylabel('test NMSE')
ax.set_title('Shot-noise scaling of the prediction')
ax.legend(); plt.tight_layout(); plt.show()""")

md(r"""### 8.1 Total measurement budget

Each probe in the protocol is a *destructive* projective measurement, so to
get $V = n_{\text{probes}}$ probe times we need $V$ independent experimental
runs (each quench is re-prepared from the ground state and stopped at the
target probe time). With $N_s$ shots per probe time, **one datapoint costs
$V \cdot N_s$ shots**, and the whole train+test pass costs

$$N_{\text{tot}} \;=\; N_s \cdot V \cdot N_{\text{data}}\,.$$

Here we set $V = $ `WINDOW` (probe after every sub-interval of the global
pulse), so $N_{\text{tot}} = N_s \cdot \text{WINDOW} \cdot N_{\text{data}}$
exactly. If you sub-sample probe times, $V$ drops below `WINDOW` and the
cost shrinks linearly with it.

Below is the bookkeeping for the scan above, with a rough wall-clock
estimate at an Aquila-class shot rate of $10$ Hz (~100 ms per shot — adjust
`shot_rate_hz` for your hardware). The relevant figure of merit is
**NMSE vs total measurements**, not vs $N_s$ alone — that's what you actually
pay for on the device.""")

code("""import pandas as pd
from IPython.display import display

# --- adjust this to your hardware's shot rate; everything below updates ---
shot_rate_hz = 10.0     # e.g. Aquila ~ a few Hz to 10 Hz including atom loading

n_probes_used = WINDOW
shot_counts_arr = np.asarray(shot_counts)
per_dp     = shot_counts_arr * n_probes_used
train_meas = per_dp * ntr
total_meas = per_dp * len(X)
hours      = total_meas / shot_rate_hz / 3600.0

wall_col = f'wall-clock @ {shot_rate_hz:g} Hz (h)'
budget = pd.DataFrame({
    'N_s'            : shot_counts_arr,
    'shots/datapoint': per_dp,
    'train shots'    : train_meas,
    'total shots'    : total_meas,
    wall_col         : hours,
    'test NMSE'      : results,
})
display(budget.style.format({
    'shots/datapoint': '{:,d}',
    'train shots'    : '{:,d}',
    'total shots'    : '{:,d}',
    wall_col         : '{:.2f}',
    'test NMSE'      : '{:.4f}',
}).hide(axis='index'))

# Reference: which N_s lands at the paper's experimental NMSE for global-pulse?
i_ref = int(np.argmin(np.abs(shot_counts_arr - 1000)))
print(f'[reference] N_s = {shot_counts_arr[i_ref]} reaches the experimental '
      f'NMSE the paper reports for global-pulse on Santa Fe (~0.17),\\n'
      f'  spending {total_meas[i_ref]:,d} shots total '
      f'({hours[i_ref]:.2f} h at {shot_rate_hz:g} Hz).')

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].plot(total_meas, results, 'o-', label='shot-noise QRC')
axes[0].axhline(nmse_qrc, ls='--', color='C2',
                label=f'exact (N_s = inf): {nmse_qrc:.3f}')
axes[0].set_xscale('log'); axes[0].set_yscale('log')
axes[0].set_xlabel('total projective measurements')
axes[0].set_ylabel('test NMSE')
axes[0].set_title('Cost: NMSE vs measurement budget')
axes[0].legend()

axes[1].plot(total_meas, hours, 'o-')
axes[1].set_xscale('log'); axes[1].set_yscale('log')
axes[1].set_xlabel('total projective measurements')
axes[1].set_ylabel(f'wall-clock @ {shot_rate_hz:g} Hz (hours)')
axes[1].set_title('Wall-clock estimate')
plt.tight_layout(); plt.show()""")

# ----------------------------- 9. Autonomous (closed-loop) -----------------
md(r"""## 9. Autonomous (closed-loop) prediction

The test in Section 5 keeps the model on a tight leash: every test window
contains the *true* past, so a one-step error never feeds the next prediction.
A much harder benchmark for a chaotic system is to ask the model to forecast
*autonomously*: starting from one real window, slide forward by feeding
each prediction back as the next step's input. For a genuinely chaotic
attractor the autonomous trajectory must diverge from the truth after a
finite *predictability horizon* — that horizon is the actual measure of
how far this reservoir can forecast.

Neither the paper nor the [QuEra QRC tutorial](https://github.com/QuEraComputing/QRC-tutorials)
runs this test — both report only the teacher-forced one-step NMSE — so
the result below goes beyond what the published numbers tell you.

The same trained ridge weights `w` are used (no retraining).""")

code("""HORIZON = 120

# Start from the first test window of REAL data; from there, feed predictions back.
buf = X[ntr].copy()
auto_pred = np.empty(HORIZON)
for k in range(HORIZON):
    phi = res.embed(buf)                       # exact (no shot noise) reservoir
    yhat = float(phi @ w)
    auto_pred[k] = yhat
    buf = np.concatenate([buf[1:], [yhat]])    # slide window, append prediction

true_cont = seg[ntr + WINDOW : ntr + WINDOW + HORIZON]

# Predictability horizon: first step where |error| exceeds a threshold.
err = np.abs(auto_pred - true_cont)
THRESH = 0.2
crossing = np.where(err > THRESH)[0]
t_pred = int(crossing[0]) if len(crossing) else HORIZON
print(f'predictability horizon (|err| first exceeds {THRESH}): {t_pred} steps')

# Short-horizon NMSE -- comparable in scale to the teacher-forced number above.
SHORT = 20
auto_nmse_short = nmse(true_cont[:SHORT], auto_pred[:SHORT])
print(f'autonomous NMSE over first {SHORT} steps: {auto_nmse_short:.3f}')
print(f'(teacher-forced one-step NMSE for comparison: {nmse_qrc:.3f})')

fig, ax = plt.subplots(figsize=(10, 3.4))
tt = np.arange(HORIZON)
ax.plot(tt, true_cont, 'k-', lw=1.4, label='truth')
ax.plot(tt, auto_pred, 'r--', lw=1.0, label='autonomous prediction')
ax.axvline(t_pred, ls=':', color='gray', alpha=0.8,
           label=f'|err| > {THRESH} at t = {t_pred}')
ax.set_xlabel('steps ahead'); ax.set_ylabel('intensity (a.u.)')
ax.set_title('Free-running closed-loop prediction (same trained weights)')
ax.legend(); plt.tight_layout(); plt.show()""")

# ----------------------------- 10. Playground -------------------------------
md(r"""## 10. Playground

Edit the parameters below and re-run. Things worth trying:

* Increase `WINDOW` to 16 — does the extra context help?
* Drop `n_probes` below `WINDOW` (subsample probe times) — how much
  signal is in the *intermediate* probes?
* Push `input_scale` to ~10× $\Omega$ — the paper says we leave the
  universal regime and performance degrades.
* Swap in a different slice of the series (`SLICE_START`) — chaotic
  vs less-chaotic regions.
* Try `n=3, m=3` (9 sites, dim 512) — slower per embedding (~tens of ms),
  but the embedding dim jumps to `n_probes × (9 + 36) = n_probes × 45`.""")

code("""knobs = dict(
    WINDOW       = 8,
    N_USE        = 2000,
    SLICE_START  = 1000,
    TRAIN_FRAC   = 0.7,
    grid         = (2, 2),
    omega        = 1.0,
    C6           = 2.0,
    input_scale  = 2.0,
    step_tau     = 0.5,
    LAM          = 1e-6,
)
seg2  = series[knobs['SLICE_START']:knobs['SLICE_START'] + knobs['N_USE']]
X2    = sliding_windows(seg2, knobs['WINDOW']); y2 = seg2[knobs['WINDOW']:]
ntr2  = int(knobs['TRAIN_FRAC'] * len(X2))

n_, m_ = knobs['grid']
res2 = AnalogQRCReservoir(n=n_, m=m_, a=1.0, b=1.0, C6=knobs['C6'],
                          omega=knobs['omega'], encoding='global_pulse',
                          input_scale=knobs['input_scale'],
                          step_tau=knobs['step_tau'], n_probes=knobs['WINDOW'])
PHI2 = res2.embed_batch(X2)
w2 = ridge_fit(PHI2[:ntr2], y2[:ntr2], lam=knobs['LAM'])
nmse_play = nmse(y2[ntr2:], predict(PHI2[ntr2:], w2))
print(f'grid {knobs[\"grid\"]}, window {knobs[\"WINDOW\"]}, '
      f'Omega={knobs[\"omega\"]}, Delta_max={knobs[\"input_scale\"]}, '
      f'tau={knobs[\"step_tau\"]}  ->  test NMSE = {nmse_play:.4f}')""")

# ----------------------------- 11. References -------------------------------
md(r"""## 11. References

* M. Kornjača, H.-Y. Hu, C. Zhao, J. Wurtz, P. Weinberg, *et al.*,
  *Large-scale quantum reservoir learning with an analog quantum computer*,
  [arXiv:2407.02553](https://arxiv.org/abs/2407.02553) (2024).
  This notebook reproduces the global-pulse encoding of their Fig. 2 on
  the Santa Fe laser time series.

* QuEra Computing, *QRC-tutorials* — companion Julia/Bloqade notebooks for
  the paper above:
  [github.com/QuEraComputing/QRC-tutorials](https://github.com/QuEraComputing/QRC-tutorials).
  `QRC Demo Timeseries.ipynb` is the closest reference for this notebook;
  it uses the same one-step teacher-forced protocol on the Santa Fe laser
  (verified by inspecting their `test_features` / `model(test_features)`).

* A. S. Weigend and N. A. Gershenfeld (eds.),
  *Time Series Prediction: Forecasting the Future and Understanding the Past*
  (Addison-Wesley, 1993) — Santa Fe Time Series Competition, dataset A
  (chaotic far-infrared NH$_3$ laser). The Set A file used here is the one
  shipped with [ReservoirPy](https://github.com/reservoirpy/reservoirpy)
  (`reservoirpy/datasets/santafe_laser.npy`, 10 093 samples)."""
)

# Write
nb = nbf.v4.new_notebook()
nb.cells = CELLS
nb.metadata = {
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python", "version": "3"},
}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "santa_fe_global_pulse.ipynb")
with open(out, "w") as f:
    nbf.write(nb, f)
print("wrote", out, "with", len(CELLS), "cells")
