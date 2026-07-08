"""Build notebooks/narma_monzani.ipynb.

Reproduces (partially) the NARMA-p benchmark of Monzani, Ricci, Nigro, Prati,
*Enforcing fading memory of noisy quantum echo state networks*
(cite/Enforcing_FM_qESN.pdf). Monzani's per-step ``U(u_t)`` is a *deep*
parametric circuit (RX(u) + RZ(u) + entanglers, repeated L times). A single
Rydberg Hamiltonian quench cannot match that per-step expressivity, so the
naive ``TrajectoryReservoir`` gives test NMSE ~ 1.0 on all NARMA-p tasks at
2x2 (documented in the notebook). Two changes restore signal:

1. **Sub-pulse multiplexing**: each input step is K sub-quenches with random
   fixed (omega, delta) anchors offset by the input ``u_t``. This emulates
   Monzani's depth using only Rydberg primitives.
2. **Full Pauli-Z correlators**: 1 + 4 + 6 + 4 + 1 = 16 features per
   measurement (the entire Z-basis), up from 11.

With these we get test NMSE well below 1 for NARMA2/3 at 4 sites -- still
well above Monzani's 7-qubit results (NARMA5 ~ 0.135 at gamma ~ 0.03,
Fig. 5; ~0.12-0.15 with only 4 of the 7 qubits measured, Fig. 4; the
paper has no 4-qubit-register benchmark), but with the correct
qualitative shape: U-shape vs gamma, NARMA2 < NARMA3 < NARMA5.

NOTE (selection protocol): lambda and gamma are selected on a validation
split (last 20% of the training block), refit on the full training block,
single test evaluation -- same pattern as scripts/verify_santa_fe_transfer.py.
An earlier version selected both on the test set and reported the selected
test score (optimistic bias); narma_monzani.ipynb outputs and
figures/narma_monzani/*.png generated before this fix must be regenerated.

Run with:  python3 notebooks/_build_narma_monzani.py
"""

import os
import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text))


# ----------------------------- 0. Title / setup -----------------------------
md(r"""# NARMA-$p$ benchmark on a measurement-feedback Rydberg reservoir (Monzani *et al.*)

**Reference.** F. Monzani, E. Ricci, L. Nigro, E. Prati,
*Enforcing fading memory of noisy quantum echo state networks*
(`cite/Enforcing_FM_qESN.pdf`, IEEE Quantum Week).

Monzani's circuit-model protocol — one input per `U(u_t)`, mid-circuit
measurement after each gate, evolution continues from the collapsed
state, amplitude-damping channel $\gamma$ between steps — is the same
*shape* as our `TrajectoryReservoir` with `meas_every=1` and our
classical-flip damping (`damp_prob = γ`, see Section 1.2). The
*difference* is per-step depth:

* **Monzani.** Each $U(u_t)$ is a deep parametric circuit
  (per-qubit $R_X(u)$, $R_Z(u)$, entanglers, $L$ layers). Per step the
  input drives $\sim 2NL$ gates.
* **Naive Rydberg version.** Each $U(u_t)$ is a *single Hamiltonian
  quench* with one input-coupled parameter ($\Delta$ or $\Omega$).

At 2×2 = 4 sites the naive Rydberg version gives test NMSE $\approx 1$
on every NARMA-$p$ at every $\gamma$ — the per-step transformation is
too shallow for the projective-measurement protocol to extract a useful
echo. We fix this without changing the *primitive* by:

1. **Sub-pulse multiplexing.** Each input step is split into $K$
   sub-quenches with random fixed anchor parameters $(\alpha_k,\beta_k)$
   and the *same* scalar input modulating each:
   $\Omega_k = \Omega_0(1+\alpha^\Omega_k + \beta^\Omega_k u_t)$,
   $\Delta_k = \alpha^\Delta_k + \beta^\Delta_k u_t$,
   duration $\tau/K$ each, measurement only at the end of all $K$.
2. **Full Pauli-Z correlators.** All $2^N - 1 = 15$ non-trivial Z products
   on the 4 sites (Z, ZZ, ZZZ, ZZZZ), plus a bias — 16 features per
   measurement instead of the 11 (bias + Z + ZZ) used elsewhere.

This restores predictive signal. The reproduction is **partial**: our
NARMA5 NMSE at 2×2 stays near 1 at the paper-matched sample sizes vs
Monzani's ~0.135 on their 7-qubit register (Fig. 5; ~0.12–0.15 with
only 4 of the 7 qubits measured, Fig. 4 — the paper has no
4-qubit-register benchmark). The remaining gap is structural — a
generic shallow analog dynamics can't fully match a deep digital
ansatz. The notebook documents where we land and why.""")

code("""import os, sys, time
from pathlib import Path
from itertools import combinations

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

from rydberg_qrc.hamiltonian import RydbergHamiltonian
from rydberg_qrc.evolution import unitary_eigh
from rydberg_qrc.train import ridge_fit, predict

FIG_DIR = Path('..') / 'figures' / 'narma_monzani'
if not FIG_DIR.parent.exists():
    FIG_DIR = Path('figures') / 'narma_monzani'
FIG_DIR.mkdir(parents=True, exist_ok=True)
def save_fig(name):
    plt.savefig(FIG_DIR / f'{name}.png', dpi=140, bbox_inches='tight')

def nmse(y, yp):
    return float(np.mean((y - yp) ** 2) / np.var(y))

def narma_monzani(u, p, alpha=0.4, beta=0.1, delta=0.1):
    \"\"\"NARMA-p target with the standard Atiya-Parlos-style input product
    (same input term as rydberg_qrc.tasks.narma):
       y_t = alpha y_{t-1} + beta * sum_{l=1..p} y_{t-l} + u_{t-p+1} * u_t + delta
    NOTE: this is NOT verbatim the paper's printed equation, which has a bare
    linear input term u_{t-p+1} (no u_t product); we keep the standard
    product form and the paper's (alpha, beta, delta) = (0.4, 0.1, 0.1).
    Bounded for alpha + p*beta < 1 (p <= 5 with these coefficients).\"\"\"
    u = np.asarray(u, dtype=float)
    n = len(u); y = np.zeros(n)
    for t in range(1, n):
        lo = max(0, t - p)
        s = y[lo:t].sum()
        u_lag = u[t - p + 1] if t - p + 1 >= 0 else 0.0
        y[t] = alpha * y[t - 1] + beta * s + u_lag * u[t] + delta
    return y

def full_correlator_features(bits):
    \"\"\"All <Z_S> for nonempty S subset of sites; Z = 2n - 1. Returns (2**N,) array
    (bias plus 2**N - 1 correlators).\"\"\"
    n_shots, n_sites = bits.shape
    z = 2.0 * bits - 1.0
    feats = [1.0]
    for r in range(1, n_sites + 1):
        for S in combinations(range(n_sites), r):
            prod = z[:, S[0]].copy()
            for s in S[1:]:
                prod = prod * z[:, s]
            feats.append(prod.mean())
    return np.array(feats)""")

# ----------------------------- 1. NARMA targets ----------------------------
md(r"""## 1. NARMA-$p$ inputs and targets

Standard NARMA convention: $u_t$ drawn uniformly from $[0,\;0.5]$.
The recursion uses Monzani's coefficients
$(\alpha,\beta,\delta) = (0.4,\,0.1,\,0.1)$ but the standard
Atiya–Parlos-style input product $u_{t-p+1}\,u_t$ (unit coefficient),
whereas the paper's printed equation has a bare linear $u_{t-p+1}$
term. The recursion stays bounded for $p\leq 5$.""")

code("""rng_in = np.random.default_rng(0)
# Match Monzani's apparent sample count from Fig. 5: ~140 train + ~60 test
# after a 50-step washout.
T = 250
u = rng_in.uniform(0.0, 0.5, size=T)

PS = [2, 3, 5]
targets = {p: narma_monzani(u, p) for p in PS}
for p in PS:
    yp = targets[p]
    print(f'NARMA{p}: range [{yp.min():.3f}, {yp.max():.3f}],  std = {yp.std():.3f}')

fig, ax = plt.subplots(figsize=(9, 2.6))
for p, color in zip(PS, ['C0', 'C2', 'C3']):
    ax.plot(targets[p][:200], lw=0.8, color=color, label=f'NARMA{p}')
ax.set_xlabel('t'); ax.set_ylabel('y_t'); ax.set_title('NARMA targets (first 200 steps)')
ax.legend(); plt.tight_layout(); save_fig('01_narma_targets'); plt.show()""")

# ----------------------------- 2. The multiplexed reservoir ---------------
md(r"""## 2. Multiplexed sub-pulse trajectory reservoir

The reservoir below is `TrajectoryReservoir`-like but with $K$ randomly
anchored Rydberg sub-quenches per input step. The anchors
$\alpha^{\Omega,\Delta}_k, \beta^{\Omega,\Delta}_k$ are drawn once at
construction and *fixed* — like the random weights of an echo-state
network or Monzani's random circuit parameters. The single scalar input
$u_t$ multiplies all $\beta_k$ simultaneously, so it modulates every
sub-pulse.

After all $K$ sub-pulses we perform one projective measurement (every
input step), record the bitstring, and re-initialise to it. Classical
amplitude damping (`damp_prob = γ`) is applied to the measured bitstring
as elsewhere in this repo (Monzani's `K1, K2` Kraus channel reduces to
this on the post-measurement classical state — see the trajectory
docstring).""")

code("""class MultiplexedTraj:
    def __init__(self, n=2, m=2, a=1.0, b=1.0, C6=2.0,
                 omega0=1.0, tau=1.0, K=8, damp_prob=0.05, seed=0):
        self.H = RydbergHamiltonian(n, m, a, b, C6)
        self.omega0, self.tau, self.K = omega0, tau, K
        self.damp_prob = damp_prob
        self.num_sites, self.dim = self.H.num_sites, self.H.dim
        self._shifts = np.arange(self.num_sites - 1, -1, -1)
        rng = np.random.default_rng(seed)
        # Fixed anchor parameters -- the analogue of random ESN weights.
        self.alpha_d = rng.normal(0.0, 1.0, K)         # Delta baseline
        self.beta_d  = rng.normal(0.0, 2.0, K)         # Delta input slope
        self.alpha_o = rng.normal(0.0, 0.3, K)         # Omega multiplier shift
        self.beta_o  = rng.normal(0.0, 0.5, K)         # Omega multiplier input slope

    def step_unitary(self, u):
        dt = self.tau / self.K
        U = np.eye(self.dim, dtype=complex)
        for k in range(self.K):
            omega = self.omega0 * (1.0 + self.alpha_o[k] + self.beta_o[k] * u)
            delta = self.alpha_d[k] + self.beta_d[k] * u
            U = unitary_eigh(self.H.matrix(omega, delta), dt) @ U
        return U

    def run_mean(self, inputs, n_shots, seed=0):
        \"\"\"Run n_shots trajectories; return (T, 2**N) full-Z-correlator feature matrix.\"\"\"
        rng = np.random.default_rng(seed)
        T = len(inputs)
        U_seq = [self.step_unitary(u) for u in inputs]
        psi = np.zeros((n_shots, self.dim), dtype=complex); psi[:, 0] = 1.0
        out = []
        for t in range(T):
            psi = psi @ U_seq[t].T
            prob = np.abs(psi) ** 2; prob /= prob.sum(axis=1, keepdims=True)
            cdf = np.cumsum(prob, axis=1)
            r = rng.random((n_shots, 1))
            cs = (cdf < r).sum(axis=1)
            bits = ((cs[:, None] >> self._shifts) & 1).astype(float)
            if self.damp_prob > 0.0:
                flip = (bits == 1) & (rng.random(bits.shape) < self.damp_prob)
                bits = np.where(flip, 0.0, bits)
            out.append(full_correlator_features(bits))
            psi[:] = 0.0
            idx = (bits.astype(int) * (1 << self._shifts)).sum(axis=1)
            psi[np.arange(n_shots), idx] = 1.0
        return np.array(out)""")

# ----------------------------- 3. Anchor one config ------------------------
md(r"""## 3. One pass at the chosen operating point

The probe in the working notes found $K=32$, $\tau=3.0$ to be a robust
operating point. We pre-compute the feature matrix once and train a
separate ridge readout for each NARMA order. NARMA evaluation uses **no
sliding window** (the reservoir is supposed to carry the memory
itself); we apply a short washout to skip the cold-start transient.

Model selection is honest: $\lambda$ is chosen on a **validation split**
(the last 20% of the training block), the readout is refit on the full
training block, and the test tail is used for a single final
evaluation (same protocol as `scripts/verify_santa_fe_transfer.py`).""")

code("""K_PULSES  = 32
TAU       = 3.0
DAMP_PROB = 0.10
ANCHOR_SD = 0
N_S       = 10000     # bumped from 1000 to bring shot noise closer to Monzani's S ~ 1e5
WASHOUT   = 50        # leaves T - WASHOUT = 200 effective samples ~140 train + 60 test
TRAIN_FRAC = 0.7
LAM_GRID  = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

def best_ridge_nmse(Phi, y):
    \"\"\"Select lambda on a validation tail (last 20% of the training block),
    refit on the full training block, single evaluation on the test tail.
    Returns (lam, nm_va, nm_tr, nm_te).\"\"\"
    X  = Phi[WASHOUT:]
    yt = y[WASHOUT:]
    ntr  = int(TRAIN_FRAC * len(X))
    nfit = int(0.8 * ntr)
    best = (None, np.inf)
    for lam in LAM_GRID:
        w = ridge_fit(X[:nfit], yt[:nfit], lam=lam)
        nm_va = nmse(yt[nfit:ntr], predict(X[nfit:ntr], w))
        if nm_va < best[1]:
            best = (lam, nm_va)
    lam, nm_va = best
    w = ridge_fit(X[:ntr], yt[:ntr], lam=lam)
    nm_tr = nmse(yt[:ntr], predict(X[:ntr], w))
    nm_te = nmse(yt[ntr:], predict(X[ntr:], w))
    return lam, nm_va, nm_tr, nm_te

t0 = time.time()
res0 = MultiplexedTraj(K=K_PULSES, tau=TAU, damp_prob=DAMP_PROB, seed=ANCHOR_SD)
Phi0 = res0.run_mean(u, n_shots=N_S, seed=0)
print(f'Phi shape = {Phi0.shape}  (4 sites -> 16 features)    wall = {time.time() - t0:.1f}s')
print()
for p in PS:
    lam, nm_va, nm_tr, nm_te = best_ridge_nmse(Phi0, targets[p])
    print(f'NARMA{p}:  lambda = {lam:.1e} (val-selected),  train NMSE = {nm_tr:.4f},  '
          f'val NMSE = {nm_va:.4f},  test NMSE = {nm_te:.4f}')""")

# ----------------------------- 4. gamma sweep (Fig. 3 analog) --------------
md(r"""## 4. NMSE vs damping $\gamma$ (Monzani Fig. 3 analog)

The headline reproduction. We sweep $\gamma\in[0,\;0.15]$ at fixed
$K, \tau$, anchor seed. Per $(\gamma, p)$: $\lambda$ is selected on the
validation split, the readout refit on the full training block, and the
test NMSE evaluated once; the per-task "best $\gamma$" is likewise
selected on validation NMSE. The expected shape (Monzani Fig. 3): each
curve **U-shaped with a minimum at intermediate $\gamma$**, NARMA-$p$
curves ordered NARMA2 < NARMA3 < NARMA5.

Reference values to compare against (the paper's register is 7 qubits
throughout — there is *no* 4-qubit-register benchmark in it):

* Monzani 7-qubit at $\gamma\sim 0.03$: NARMA2 ~ 0.012, NARMA5 ~ 0.135 (Fig. 5)
* Monzani Fig. 4 varies the number of **measured** qubits (2–7) on the
  same 7-qubit register; with 4 of 7 measured, NARMA5 at
  $\gamma\sim 0.03$ is ~0.12–0.15.

We're at 2×2 = 4 sites here, so there is no exact head-to-head — the
7-qubit numbers above are the (favorable-to-Monzani) reference.""")

code("""gammas = np.array([0.00, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.13, 0.15])

nmse_grid = {p: np.full(len(gammas), np.nan) for p in PS}
val_grid  = {p: np.full(len(gammas), np.nan) for p in PS}
lam_grid  = {p: np.full(len(gammas), np.nan) for p in PS}

for j, g in enumerate(gammas):
    t0 = time.time()
    res_j = MultiplexedTraj(K=K_PULSES, tau=TAU, damp_prob=g, seed=ANCHOR_SD)
    Phi_j = res_j.run_mean(u, n_shots=N_S, seed=0)
    for p in PS:
        lam, va, _, te = best_ridge_nmse(Phi_j, targets[p])
        nmse_grid[p][j] = te
        val_grid[p][j]  = va
        lam_grid[p][j]  = lam
    print(f'gamma = {g:5.3f}   wall = {time.time() - t0:5.1f}s   '
          f'NMSE: ' + '  '.join(f'p={p}:{nmse_grid[p][j]:.3f}' for p in PS))""")

code("""fig, ax = plt.subplots(figsize=(8.5, 4.2))
colors = {2: 'C0', 3: 'C2', 5: 'C3'}
for p in PS:
    j_min = int(np.nanargmin(val_grid[p]))   # gamma selected on validation NMSE
    ax.plot(gammas, nmse_grid[p], 'o-', color=colors[p], lw=1.6,
            label=f'NARMA{p}  (val-selected γ={gammas[j_min]:.2f}: '
                  f'test {nmse_grid[p][j_min]:.3f})')
# Monzani reference: 7-qubit register, NARMA5 ~ 0.135 at gamma = 0.03 (Fig. 5);
# measuring only 4 of the 7 qubits leaves it ~0.12-0.15 (Fig. 4).
ax.axhline(0.135, ls=':', color='gray', alpha=0.7,
           label='Monzani 7-qubit, NARMA5 (γ≈0.03): ~0.135')
ax.set_xlabel(r'amplitude damping $\gamma$ (= damp_prob)')
ax.set_ylabel('test NMSE'); ax.set_ylim(0, 1.1)
ax.set_title(f'NARMA-p, 2×2 multiplexed trajectory QRC,  K={K_PULSES}, τ={TAU}, N_s={N_S}')
ax.grid(True, alpha=0.3); ax.legend(loc='lower left', fontsize=9)
plt.tight_layout(); save_fig('02_nmse_vs_gamma'); plt.show()

print()
for p in PS:
    j = int(np.nanargmin(val_grid[p]))
    print(f'NARMA{p}: test NMSE = {nmse_grid[p][j]:.4f} at val-selected gamma = '
          f'{gammas[j]:.3f}, lambda = {lam_grid[p][j]:.1e}')""")

# ----------------------------- 5. Prediction plots -------------------------
md(r"""## 5. Predictions vs ground truth at the selected $\gamma$ per task

Monzani Fig. 5 shows time-domain overlays of prediction vs target for
NARMA2 and NARMA5 at $\gamma=0.03$. We do the same with each task's
validation-selected $\gamma$ from the sweep above.""")

code("""fig, axes = plt.subplots(len(PS), 1, figsize=(10, 2.4 * len(PS)), sharex=True)
for ax, p in zip(axes, PS):
    j  = int(np.nanargmin(val_grid[p]))   # gamma selected on validation NMSE
    g  = gammas[j]
    res_p = MultiplexedTraj(K=K_PULSES, tau=TAU, damp_prob=g, seed=ANCHOR_SD)
    Phi_p = res_p.run_mean(u, n_shots=N_S, seed=0)
    X  = Phi_p[WASHOUT:]
    yt = targets[p][WASHOUT:]
    ntr = int(TRAIN_FRAC * len(X))
    w  = ridge_fit(X[:ntr], yt[:ntr], lam=float(lam_grid[p][j]))
    yh = predict(X, w)
    t_show = np.arange(WASHOUT, WASHOUT + len(X))
    ax.plot(t_show, yt, 'k-', lw=1.1, label='target')
    ax.plot(t_show, yh, 'r-', lw=0.9, alpha=0.85, label='QRC')
    ax.axvline(WASHOUT + ntr, ls='--', color='gray', alpha=0.5, lw=0.8)
    nm_te = nmse(yt[ntr:], yh[ntr:])
    ax.set_ylabel(f'NARMA{p}')
    ax.set_title(f'γ = {g:.3f}, test NMSE = {nm_te:.4f}', fontsize=10)
    if ax is axes[0]:
        ax.legend(loc='upper right', fontsize=8)
axes[-1].set_xlabel('t')
plt.tight_layout(); save_fig('03_predictions'); plt.show()""")

# ----------------------------- 6. Discussion -------------------------------
md(r"""## 6. What this shows

Sample sizes here are deliberately matched to Monzani's published
benchmark — $T = 250$ total (washout 50, ~140 train + ~60 test, lifted
directly from their Fig. 5 axis range) and $N_s = 10^4$ shots
(an order of magnitude below their $10^5$, but two orders above our
earlier exploratory value). Single anchor seed, single random NARMA
input realization.

> **Protocol note.** $\lambda$ and $\gamma$ are selected on a
> validation split (last 20% of the training block), refit on the full
> training block, single test evaluation. An earlier version of this
> notebook selected both on the test set and reported the selected
> test score — an optimistic bias — so any outputs or figures cached
> before this fix (e.g. "NARMA2 ~ 0.33, NARMA3 ~ 0.44") are
> not comparable and must be regenerated by re-executing the notebook.

* The qualitative claim is reproduced: **NMSE has a clear minimum at
  intermediate $\gamma$**, and **NARMA2 < NARMA3** in test NMSE.
  Without any damping ($\gamma = 0$) the protocol sits in the
  doubly-stochastic relaxation regime and NMSE is around 1.
* **NARMA2 and NARMA3** reach test NMSE well below 1 at intermediate
  $\gamma$ (see the sweep printout above for the current numbers).
  Monzani's 7-qubit NARMA2 is ~0.012 (Fig. 5), so we remain well above
  their floor at matched sample sizes.
* **NARMA5 NMSE ~ 1**, *does not* drop below 1. This is the
  high-memory task and the 140-sample training set is simply too small
  for our 16-feature ridge to fit the order-5 recursion reliably
  (Monzani averages 15 trials in Fig. 3, which would smooth a curve
  like ours into something better behaved at p=5). The longer
  $T = 1200$ series of the earlier exploratory commit did better on
  NARMA5, but its score was test-selected and is not comparable.
* The remaining gap to Monzani's numbers is structural: their
  per-step transformation is a deep parametric circuit (many
  input-coupled gates per step), ours is a multiplexed stack of $K$
  single-parameter Rydberg quenches. The 16-dim Hilbert space at 2×2
  also caps the linear-readout expressivity. Scaling to 3×3 is the
  most direct lever — feature dim $2^9 = 512$.

## References

* F. Monzani, E. Ricci, L. Nigro, E. Prati,
  *Enforcing fading memory of noisy quantum echo state networks*,
  `cite/Enforcing_FM_qESN.pdf`. The original benchmark this notebook
  partially reproduces.
* The single-quench trajectory protocol is implemented in
  `rydberg_qrc.TrajectoryReservoir` (see `santa_fe_trajectory.ipynb`).""")

# Write
nb = nbf.v4.new_notebook()
nb.cells = CELLS
nb.metadata = {
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python", "version": "3"},
}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "narma_monzani.ipynb")
with open(out, "w") as f:
    nbf.write(nb, f)
print("wrote", out, "with", len(CELLS), "cells")
