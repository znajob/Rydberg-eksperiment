"""Build notebooks/playground.ipynb from inlined cell sources.

Run with:  python notebooks/_build_playground.py
This script is the single source of truth for the playground notebook layout.
"""

import os
import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text))


# -------- 0. Title & setup --------
md(r"""# Rydberg QRC playground

Interactive walkthrough of the simulation findings. Each section is
self-contained: change a parameter, re-run, see what shifts. The companion
note (`note/qrc_rydberg_note.pdf`) gives the physics; this notebook lets you
poke at it numerically.

**Outline**
1. Setup
2. The Rydberg model on a $n\times m$ grid
3. Closed reservoir, windowed memory
4. Measurement-every-step degeneracy (no dissipation $\Rightarrow$ no signal)
5. Dissipative reservoir with controllable damping ($\gamma$)
6. State-vector trajectory engine + classical-flip damping
7. The three performance "edges": $\gamma$, $\tau$, $C_6$
8. Level-spacing statistics across grid sizes (incl. 4×4)
9. Free-form playground

Most cells run in seconds; the only slow ones are flagged.""")

code("""import os, sys
from pathlib import Path

# Make the repo's rydberg_qrc importable regardless of where Jupyter was launched.
sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

import rydberg_qrc as rq
from rydberg_qrc import (RydbergReservoir, windowed_target,
                         MeasurementFeedbackReservoir,
                         DampedReservoir, TrajectoryReservoir,
                         RydbergHamiltonian, parameters as P)
from rydberg_qrc.diagnostics import (level_spacing_ratio, level_spacing_ratio_chebyshev,
                                      POISSON, GOE)
from rydberg_qrc.tasks import narma
from rydberg_qrc.train import (ridge_fit, predict, nrmse,
                                memory_capacity, task_nmse)

print('rydberg_qrc version', rq.__version__)""")

# -------- 1. The Rydberg model --------
md(r"""## 1. The Rydberg model

The driven Rydberg Ising Hamiltonian (rotating frame, $\hbar=1$) is
$$H(t)=\frac{\Omega(t)}{2}\sum_i\sigma^x_i-\Delta(t)\sum_i n_i+\sum_{i<j}V_{ij}n_in_j,
\qquad V_{ij}=C_6/r_{ij}^6.$$
On the $2\times2$ rectangle the distances are $a$, $b$, and $\sqrt{a^2+b^2}$. The
class `RydbergHamiltonian` precomputes the embedded operators and the
interaction term. For >12 sites it switches to a sparse representation
automatically.""")

code("""H = RydbergHamiltonian(2, 2, a=1.0, b=1.2, C6=4.0)
print('num_sites =', H.num_sites, '  Hilbert dim =', H.dim, '  sparse =', H.sparse)
print('positions:\\n', H.positions)
print('pairwise V_ij:\\n', H.V.round(3))""")

# -------- 2. Closed reservoir + windowed memory --------
md(r"""## 2. Closed reservoir, no fading memory $\to$ windowed protocol

Pure unitary dynamics has no fading memory: information about each input is
scrambled across the unbounded history with no decay, and a linear readout
can't isolate recent inputs (`run` gives NRMSE~1 for any delayed recall). The
**restart/windowed protocol** explicitly bounds the memory by re-preparing
the ground state and replaying the last $W$ inputs, with temporal multiplexing
to enlarge the feature vector.

Try changing `W`, the input scale, or `tau_us` and watch the NRMSE-vs-delay
profile shift. In-window delays should be recoverable; the cutoff at $d=W$
should be sharp.""")

code("""rng = np.random.default_rng(0)
W = 5
res = RydbergReservoir.from_physical(a_um=8.0, b_um=9.0, omega_mhz=2.0,
        delta0_mhz=1.0, input_scale_mhz=3.0, tau_us=0.1, n_atoms=150)

u = rng.random(800)
X = res.run_windowed(u, window=W, multiplex=True)
ntr = len(X) // 2

errs = []
for d in range(W + 2):
    y = windowed_target(u, W, d)
    w = ridge_fit(X[:ntr], y[:ntr], lam=1e-8)
    errs.append(nrmse(y[ntr:], predict(X[ntr:], w)))

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(range(W + 2), errs, 'o-')
ax.axvspan(-0.5, W - 0.5, alpha=0.1, color='C0', label='in window')
ax.set_xlabel('delay $d$'); ax.set_ylabel('NRMSE')
ax.set_title(f'Windowed memory profile (W={W})')
ax.legend(); plt.show()""")

# -------- 3. Measurement-every-step degeneracy --------
md(r"""## 3. Measurement-every-step is degenerate

If we just measure every step and continue (no damping, no feedback), the
transition matrix $T=|U|^2$ is **doubly stochastic**, the configuration
distribution relaxes to uniform, and single-time means $\langle n_i\rangle$
lose all input dependence. Below the per-site means decay toward $1/2$ over
just a few steps under any random input -- the input is invisible to the
readout. Adding feedback into $(\Omega,\Delta)$ helps only marginally; the real
fix is a non-unital channel (damping). See Sections 4 & 5.""")

code("""res_m = MeasurementFeedbackReservoir(n=2, m=2, C6=2.0, tau=0.7,
                                     input_scale=1.0, feedback_gain=0.0,
                                     restart='collapse')
u = np.random.default_rng(0).random(40)
means = res_m.run_ensemble(u)

fig, ax = plt.subplots(figsize=(5, 3))
for i in range(4):
    ax.plot(means[:, i], label=f'$\\\\langle n_{i}\\\\rangle$')
ax.axhline(0.5, ls=':', color='k', label='uniform fixed point')
ax.set_xlabel('step'); ax.set_ylabel(r'$\\langle n_i \\rangle$')
ax.set_title('Doubly-stochastic relaxation to uniform')
ax.legend(ncol=3, fontsize=8); plt.show()""")

# -------- 4. Dissipative reservoir + optimal gamma --------
md(r"""## 4. Dissipative reservoir: an *optimal* damping rate

A tunable non-unital channel — amplitude damping toward the ground state, i.e.
Rydberg decay $|r\rangle\to|g\rangle$ — breaks the degeneracy. The damping
rate $\gamma$ is the new hyperparameter: too little and the state is
maximally mixed (no signal); too much and recent inputs overwrite earlier
ones too fast. Expect a clear capacity optimum at intermediate $\gamma$.""")

code("""base = dict(n=2, m=2, a=1.0, b=1.2, C6=4.0, tau=1.0,
            omega0=1.0, delta0=0.5, input_scale=2.0)
u = np.random.default_rng(0).random(1000)

gammas = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7]
mcs = []
for g in gammas:
    r = DampedReservoir(gamma=g, **base)
    X = r.run(u, washout=50)
    _, mc = memory_capacity(X, u, 50, max_delay=6)
    mcs.append(mc)

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(gammas, mcs, 'o-')
ax.set_xlabel(r'damping $\\gamma$'); ax.set_ylabel('memory capacity')
ax.set_title('Optimal damping (dissipative edge)')
plt.show()
print('best:', gammas[int(np.argmax(mcs))], '-> MC =', round(max(mcs), 2))""")

# -------- 5. State-vector trajectory engine --------
md(r"""## 5. State-vector trajectory engine + classical-flip damping

The trajectory picture needs **only a state vector**: measurement collapses
to a classical configuration, and damping is just a **classical bit flip**
($|r\rangle\to|g\rangle$ with probability $\gamma$) applied to the measured
bits. On post-measurement populations this is exactly amplitude damping, but
the simulation never needs a density matrix — so the same physics scales to
$4\times4$ (a 65536-amplitude state vector is 1 MB; its density matrix is
infeasible).

The check below compares the trajectory average over many shots to the exact
density-matrix ensemble. The points should sit on the diagonal.""")

code("""kw = dict(n=2, m=2, a=1.0, b=1.2, C6=4.0, tau=1.0,
          omega0=1.0, delta0=0.5, input_scale=2.0)
u = np.random.default_rng(0).random(40)

exact = DampedReservoir(gamma=0.2, **kw).run(u)[:, 1:5]
traj  = TrajectoryReservoir(damp_prob=0.2, **kw).run_mean(
            u, n_shots=2000, rng=np.random.default_rng(1))[:, 1:5]

fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.plot([0, 1], [0, 1], 'k--', lw=1)
ax.scatter(exact.ravel(), traj.ravel(), s=10, alpha=0.5)
ax.set_xlabel('exact density matrix'); ax.set_ylabel('trajectory avg (2000 shots)')
ax.set_title('Classical-flip damping = amplitude damping')
plt.show()""")

# -------- 6. The three edges --------
md(r"""## 6. The three performance "edges"

Each control knob has a capacity optimum:

* **Temporal** ($\tau$): too short is near-identity, too long over-scrambles.
* **Parametric** ($C_6 \sim V/\Omega$): too little interaction is purely linear; too much locks the system in the frozen blockaded manifold.
* **Dissipative** ($\gamma$): same as Section 4.

The dissipative edge is the sharpest. Tasks needing long memory favour the
non-chaotic side; tasks needing strong nonlinearity favour the chaotic side
— so the *useful* optimum is task-dependent (compare MC and NARMA-2 NMSE
within each panel).""")

code("""rng = np.random.default_rng(0)
u = 0.5 * rng.random(800)
y = narma(u, order=2)
base = dict(n=2, m=2, a=1.0, b=1.2, omega0=1.0, delta0=0.5, input_scale=2.0)

def evaluate(res):
    X = res.run(u, washout=50)
    _, mc = memory_capacity(X, u, 50, max_delay=6)
    return mc, task_nmse(X, y, washout=50)

scans = [
    (r'damping $\\gamma$', [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7],
     lambda v: DampedReservoir(C6=4.0, tau=1.0, gamma=v, **base)),
    (r'step time $\\tau$', [0.1, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0],
     lambda v: DampedReservoir(C6=4.0, tau=v, gamma=0.1, **base)),
    (r'interaction $C_6$', [0.0, 0.5, 2.0, 4.0, 8.0, 20.0, 60.0],
     lambda v: DampedReservoir(C6=v, tau=1.0, gamma=0.1, **base)),
]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (xlabel, vals, make) in zip(axes, scans):
    mc, nm = [], []
    for v in vals:
        a, b = evaluate(make(v)); mc.append(a); nm.append(b)
    ax.plot(vals, mc, 'o-', color='C0'); ax.set_xlabel(xlabel)
    ax.set_ylabel('MC', color='C0'); ax.tick_params(axis='y', labelcolor='C0')
    ax2 = ax.twinx()
    ax2.plot(vals, nm, 's--', color='C3')
    ax2.set_ylabel('NARMA-2 NMSE', color='C3'); ax2.tick_params(axis='y', labelcolor='C3')
fig.suptitle('Performance edges (2x2)')
plt.tight_layout(); plt.show()""")

# -------- 7. Level statistics & size scaling --------
md(r"""## 7. Level-spacing statistics: chaos $\to$ GOE with size

The level-spacing ratio $\langle r\rangle$ distinguishes integrable (Poisson,
0.386) from chaotic (GOE, 0.536) spectra. Within a single symmetry sector,
which we get for free by adding weak on-site disorder (physically supplied
by the $\sqrt{n}$ number/position fluctuations of the experiment), the
statistic is meaningful.

For $2\times2$ and $3\times3$ we use the full spectrum; for $4\times4$ ($2^{16}$
states) we use a Chebyshev-polynomial-filtered interior block (matvec-only,
~3 GB, no factorization). The 4×4 points below are *precomputed* (each takes
~18 min single-threaded) — uncomment the cell beneath to recompute on your
hardware.""")

code("""C6s = np.geomspace(0.2, 200, 12)

def curve(n, m, n_real, seed=0):
    rng = np.random.default_rng(seed); means = []
    for C6 in C6s:
        H = RydbergHamiltonian(n, m, 1.0, 1.0, C6)
        rs = []
        for _ in range(n_real):
            eps = 0.5 * (2 * rng.random(H.num_sites) - 1)
            Md = H.matrix(1.0, 0.5) + sum(e * H.n_op[i] for i, e in enumerate(eps))
            rs.append(level_spacing_ratio(Md))
        means.append(np.nanmean(rs))
    return means

m22 = curve(2, 2, n_real=250)
m33 = curve(3, 3, n_real=8)
PRECOMP_4x4 = ([0.5, 2.0, 20.0], [0.548, 0.535, 0.547])

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogx(C6s, m22, 'o-', label='2x2 (full)')
ax.semilogx(C6s, m33, 'o-', label='3x3 (full)')
ax.semilogx(*PRECOMP_4x4, 'D', ms=10, label='4x4 (Chebyshev bulk, precomputed)')
ax.axhline(GOE, ls=':'); ax.text(0.25, GOE + 0.005, 'GOE')
ax.axhline(POISSON, ls=':', color='gray'); ax.text(0.25, POISSON + 0.005, 'Poisson')
ax.set_xlabel(r'interaction $C_6$ (a.u.)'); ax.set_ylabel(r'$\\langle r \\rangle$')
ax.set_title('Level-spacing ratio vs interaction (with disorder)')
ax.legend(); plt.show()""")

md(r"""**(Slow) recompute the 4×4 points on a multicore box.** Each point is
~18 min single-threaded here; on your hardware it should be a few minutes
each. Uncomment to run.""")

code("""# rng = np.random.default_rng(0)
# C6_test = [0.5, 2.0, 20.0]
# fresh = []
# for C6 in C6_test:
#     H = RydbergHamiltonian(4, 4, 1.0, 1.0, C6)
#     eps = 0.5 * (2 * rng.random(16) - 1)
#     M = H.matrix(1.0, 0.5) + sum(e * H.n_op[i] for i, e in enumerate(eps))
#     fresh.append(level_spacing_ratio_chebyshev(M, n_levels=300, seed=0))
# print(dict(zip(C6_test, [round(x, 3) for x in fresh])))""")

# -------- 8. Experiment recipe --------
md(r"""## 8. From simulation to experiment

The settings below are what we would *recommend running on the apparatus* —
chosen so the simulation, the experimental shots, and the linear-readout
training all live in the same regime. Beneath the parameters we (i) show what
the simulator predicts at those settings, then (ii) give the concrete
experimental protocol.

### 8.1 Recommended parameters

| Quantity | Value | Why |
|---|---|---|
| Atoms | $^{133}$Cs (single isotope) | This setup |
| Rydberg state | $\lvert nS_{1/2}\rangle$ or $\lvert nD\rangle$, $n\!\sim\!70$–$80$ | $R_b$ a few µm, lifetime tens of µs |
| Atoms per trap | $N\!=\!100$–$200$ ($\sqrt N \approx 10$–$14$) | Superatom limit, collective Rabi $\sqrt N\,\Omega$ |
| Geometry | rectangle $a\!=\!6$ µm, $b\!=\!8$ µm | Spacings straddle $R_b\!\approx\!5.5$ µm at these settings ($a\!\approx\!1.1R_b$, $b\!\approx\!1.5R_b$; see the printout below) — interactions strong but not frozen, and the rectangle gives three distinct couplings |
| Single-atom Rabi | $\Omega/2\pi = 2$ MHz $\Rightarrow$ $\Omega_N/2\pi \approx 24$ MHz | Standard two-photon, well within Bernien-era reach |
| Detuning bias | $\Delta_0/2\pi = 1$ MHz | Near-resonant, breaks symmetry |
| Input scale | $\Delta_\text{in}/2\pi = \pm 3$ MHz (additive in $\Delta$) | $\sim\Omega_N$, gives input-dependent rotations |
| Step time | $\tau = 0.1$ µs | $\Omega_N\tau\sim 15$ rad (mixing-rich), $V\tau$ moderate |
| Damping | $\gamma\!\sim\!0.1$ per step | Near the optimum of the dissipative edge (Sec. 4) |
| Readout | site-resolved fluorescence | Counts $\hat N^r_i$ per trap, per shot |
| Shots / sequence | $S\!\sim\!10^3$ | Resolves $\langle n_i\rangle$ to $\sim 1/\sqrt S$ |

*Note on $C_6$.* `parameters.py` carries the **Cs** $nS_{1/2}$ coefficients
computed with ARC (`getC6perturbatively`). ARC's convention is
$V = -C_{6,\mathrm{ARC}}/R^6$ and it returns negative values for these
states, i.e. the physical interaction is **repulsive** (blockade) — see the
`parameters.py` docstring for the full sign discussion. No substitution is
needed when calibrating against the apparatus; for scale, the Rb 70S value
(Bernien 2017 fit) is ~33% larger than Cs 70S. The dimensionless ratios
$V\tau$, $\Omega\tau$, $V/\Omega$ — which set the reservoir regime — are
controlled by your choice of $a,b,\tau$.""")

code("""exp = dict(
    n=2, m=2,
    a_um=6.0, b_um=8.0,
    state='70S',                 # Cs 70S, ARC C6 (repulsive; see parameters.py)
    omega_mhz=2.0,
    delta0_mhz=1.0,
    input_scale_mhz=3.0,
    tau_us=0.1,
    n_atoms=150,
    gamma=0.1,
)
res = DampedReservoir.from_physical(**exp)

two_pi = 2 * np.pi
iu = np.triu_indices(res.num_sites, 1)
print(f'collective Rabi  Omega_N/2pi = {res.omega0/two_pi:.1f} MHz')
print(f'blockade radius  R_b         = {(res.H.C6/res.omega0)**(1/6):.1f} um')
print(f'V_ij/2pi (MHz)               = {(res.H.V[iu]/two_pi).round(2)}')
print(f'per-step rotation Omega_N*tau= {res.omega0*res.tau:.2f} rad')
print(f'per-step damping gamma       = {res.gamma} (~Rydberg decay over tau)')""")

md(r"""### 8.2 What the simulation predicts at those parameters

We drive the reservoir with a uniform random input on $[0,\tfrac12]$ (kept low
to keep NARMA stable) and read out the site populations and pairwise
correlations. Expect a useful (non-trivial) **memory capacity** out to a few
delays, a moderate **NARMA-2 NMSE**, and per-site populations that visibly
track the input. These are the curves a working experimental shot should
reproduce in expectation.""")

code("""rng = np.random.default_rng(0)
u = 0.5 * rng.random(1200)
y = narma(u, order=2)

X = res.run(u, washout=80)
mc_per, mc_total = memory_capacity(X, u, 80, max_delay=8)
nmse = task_nmse(X, y, washout=80)
print(f'memory capacity (max delay 8):   MC = {mc_total:.2f}')
print(f'NARMA-2 NMSE:                    {nmse:.3f}')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4))
ax1.bar(range(len(mc_per)), mc_per)
ax1.set_xlabel(r'delay $\\tau$'); ax1.set_ylabel(r'$MC_\\tau$')
ax1.set_title(f'Memory profile  (total MC = {mc_total:.2f})')

# A short time slice of <n_i> for the four superatoms.
n_traces = X[:80, 1:5]
for i in range(4):
    ax2.plot(n_traces[:, i], label=f'site {i}', lw=1)
ax2.set_xlabel('step'); ax2.set_ylabel(r'$\\langle n_i\\rangle$')
ax2.set_title('Per-site populations (input-tracking)')
ax2.legend(ncol=4, fontsize=8); plt.tight_layout(); plt.show()""")

md(r"""### 8.3 How to run the experiment

A single experimental sequence (one shot of length $T$):

1. **Load** the four tweezers from the MOT, $N\!\approx\!150$ Cs atoms each
   (Poissonian; the $\sqrt N$ spread is *recorded*, not noise — see §3 of the
   note). Optically pump to a clean $m_F$ sub-level on the ground manifold.
2. **Calibrate $\Omega_N$** once per session by driving a single trap to
   resonance and measuring its Rabi oscillation; verify $\sqrt N$
   enhancement and choose $n$ so that $R_b\!\sim\!\max(a,b)$.
3. **Inject the input.** For step $k = 1, \dots, T$:
   * Set $\Omega(t)=\Omega^{(0)}$, $\Delta(t)=\Delta_0 + s\,u_k$ for a
     window of duration $\tau\!\approx\!100$ ns. The drive is global; the
     $\sqrt{N_i}$ spread already makes the four traps respond heterogeneously.
   * Let the system evolve coherently — natural Rydberg decay during $\tau$
     provides damping $\gamma = 1-\exp(-\Gamma\tau)$, where $\Gamma$ is the
     Rydberg-state decay rate (set by the chosen $n$). Tune $n$ (hence $\Gamma$)
     and $\tau$ to sit near the optimum of §4.
   * **Measure all Rydberg occupations** by site-resolved fluorescence;
     record the bit pattern $m_k = (b_1,\dots,b_4)$.
   * **Re-prepare** the next initial state from $m_k$: either repump everything
     to $|g\rangle$ (simple, then re-prepare any biased state) or, for the
     genuine trajectory picture (§5), prepare each trap in the *measured*
     state with an extra classical bit flip toward $|g\rangle$ with probability
     $\gamma$ — that single classical operation is the entire damping channel.
4. **Average over $S\!\sim\!10^3$ shots** of the *same* input sequence to
   estimate $\langle n_i\rangle_k$ and $\langle n_i n_j\rangle_k$ — the feature
   vector $\mathbf{x}_k$.
5. **Train the readout offline.** Ridge regression on the design matrix
   $X=[\mathbf{x}_1;\dots;\mathbf{x}_T]$ versus the target sequence (NARMA, STM,
   …). Use a washout of $\sim 50$ steps.

### 8.4 Practical tips & honest caveats

* **Single-atom resolved imaging is a major asset.** It lets you record the
  position of every Rydberg excitation each shot, turning the cloud's
  position/number disorder into a measured (rather than averaged) resource
  — see §6 of the note.
* **Sit at the dissipative edge.** Sec. 4 shows $\gamma\!\approx\!0.05$–$0.2$ is
  optimal here. Choose $n$ and $\tau$ accordingly; if natural decay is too
  slow, you can implement extra damping as a *classical* probabilistic reset
  after the measurement (the simulator's `damp_prob`).
* **Disorder breaks symmetry**, both physically (positions, $\sqrt n$ loading)
  and for the chaos diagnostic (Sec. 7). Do *not* engineer it away — record it.
* **Watch the Rydberg lifetime budget.** Total sequence time $T\tau$ should
  stay within a few times the Rydberg lifetime; otherwise atom loss
  dominates. For $n\!\sim\!70$, $\tau\!=\!0.1$ µs, that's $T\!\lesssim$ a few
  hundred steps per uninterrupted sequence (with re-loading between).""")

# -------- 9. Playground --------
md(r"""## 9. Free-form playground

Edit the parameters below and re-run. Everything here is the *dissipative*
2x2 reservoir on benchmarked tasks.

Some questions to chase:
* Push `n_atoms` up to 200 (collective Rabi $\sqrt{N}\Omega$ grows): does the
  optimum $\gamma$ shift?
* Try anisotropic geometry $a\ll b$ (ladder/dimer topology) — what happens
  to the parametric edge?
* Replace the input range with a NARMA-friendly $[0, 0.5]$ and target
  NARMA-3 instead of NARMA-2. Where does the system fail?""")

code("""# --- knobs ---
params = dict(
    n=2, m=2,
    a_um=8.0, b_um=9.0,          # rectangle edges (try anisotropy)
    omega_mhz=2.0,
    delta0_mhz=1.0,
    input_scale_mhz=3.0,
    tau_us=0.1,
    n_atoms=150,                  # superatom (collective sqrt(N)*Omega)
    gamma=0.1,                    # damping rate
)
task_order = 2

# --- run ---
res = DampedReservoir.from_physical(**params)
rng = np.random.default_rng(0)
u = 0.5 * rng.random(1000)
y = narma(u, order=task_order)
X = res.run(u, washout=50)
mc_per, mc_total = memory_capacity(X, u, 50, max_delay=8)
nmse = task_nmse(X, y, washout=50)

fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(range(len(mc_per)), mc_per)
ax.set_xlabel('delay'); ax.set_ylabel(r'$MC_\\tau$')
ax.set_title(f'MC total={mc_total:.2f},   NARMA-{task_order} NMSE={nmse:.3f}')
plt.show()""")

# Build & write
nb = nbf.v4.new_notebook()
nb.cells = CELLS
nb.metadata = {
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python", "version": "3"},
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "playground.ipynb")
with open(out, "w") as f:
    nbf.write(nb, f)
print("wrote", out, "with", len(CELLS), "cells")
