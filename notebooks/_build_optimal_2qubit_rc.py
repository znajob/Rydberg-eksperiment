"""Build notebooks/optimal_2qubit_rc.ipynb.

A short, self-contained sub-project: what is the OPTIMAL memory capacity of a
small reservoir computer under the fixed trajectory protocol
    U(x) -> projective measurement -> conditional rotation,
and what U(x), theta achieve it? For 1-2 qubits the problem is small enough to
(i) compute MC exactly (no sampling), (ii) bound it analytically, and
(iii) optimize U(x) and theta to saturate the bound.

The heavy optimization is done by scripts/optimize_nqubit_rc.py (results cached
in scripts/optimal_nqubit_rc_result.json); this notebook loads those, verifies
the MC_tau profiles, derives the bound, and exhibits closed-form constructions.

Run with:  python3 notebooks/_build_optimal_2qubit_rc.py
"""
import os
import nbformat as nbf

CELLS = []
def md(t): CELLS.append(nbf.v4.new_markdown_cell(t))
def code(t): CELLS.append(nbf.v4.new_code_cell(t))


# =====================================================================
md(r"""# Optimal memory capacity of a 1-4 qubit reservoir computer

**Protocol (fixed).** At each step we apply an input-encoding unitary
$U(x_t)$, do a projective measurement in the computational basis, and apply
a **conditional rotation**: every qubit that measured $\lvert 1\rangle$ is
rotated by $\theta$ toward $\lvert 0\rangle$
($\lvert 1\rangle \to i\sin\tfrac{\theta}{2}\lvert 0\rangle +
\cos\tfrac{\theta}{2}\lvert 1\rangle$, the $R_X$ form of Ricci/Monzani Eq. 6).
The reservoir then evolves from that (pure) state. We **optimize $U(x)$ and
$\theta$** to maximize the linear memory capacity
$\mathrm{MC} = \sum_\tau \mathrm{MC}_\tau$,
$\mathrm{MC}_\tau = \mathrm{Corr}(u_{t-\tau}, \hat u_{t-\tau})^2$.

**Why this is tractable.** Because we measure and re-prepare every step, the
*shot-averaged* reservoir is a **classical mixture** over the $2^N$ fixed pure
states $\lvert\psi_b\rangle$ (the rotated images of the basis states). Writing
the mixture as a probability vector $p$ over the $2^N$ outcomes, one step is a
linear, input-driven Markov update

$$q_t = T(x_t)\,p_{t-1},\quad p_t=q_t,\qquad
T(x)_{c,b}=\lvert\langle c\rvert U(x)\lvert\psi_b\rangle\rvert^2 ,$$

and every Pauli-$Z$ correlator is a **linear** functional of $q$. So MC is
computed **exactly** (propagate a $2^N$-vector; no Monte-Carlo), and the whole
question becomes a small linear-reservoir optimization.""")

# =====================================================================
md(r"""## 1. The bound: $\mathrm{MC}_\mathrm{total}\le 2^N-1$

The reservoir state $q$ lives on the simplex of $2^N$ outcomes, i.e. a
$(2^N-1)$-dimensional set (one constraint, $\sum q=1$). The readout uses the
full set of Pauli-$Z$ correlators $\{1, Z_i, Z_iZ_j,\dots\}$, which is an
**invertible linear map** of $q$ — so the linear readout can access the entire
$(2^N-1)$-dimensional state and nothing more. Jaeger's theorem (total linear
memory capacity $\le$ dimension of the reservoir state space) then gives

$$\boxed{\ \mathrm{MC}_\mathrm{total}\ \le\ 2^N-1\ }$$

$\;\;\Rightarrow\;$ **1, 3, 7, 15 for $N=1,2,3,4$.** Below we show the bound is
*tight* and saturated exactly for $N=1$ (analytic), $N=2$ and $N=3$ (a structured
ansatz reaches $\mathrm{MC}\approx 7$). For $N=4$ the optimizer reaches
$\mathrm{MC}\approx 12.7$ of $15$ — saturating the bound gets harder as the number
of modes grows (Section 5).""")

code("""import sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

REPO = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from optimize_nqubit_rc import ExactRC, StructuredAnsatz
from rydberg_qrc.train import memory_capacity

FIG_DIR = REPO / 'figures' / 'optimal_2qubit_rc'
FIG_DIR.mkdir(parents=True, exist_ok=True)
def save_fig(name): plt.savefig(FIG_DIR / f'{name}.png', dpi=140, bbox_inches='tight')

# cached optima from scripts/optimize_nqubit_rc.py
RES = json.loads((REPO / 'scripts' / 'optimal_nqubit_rc_result.json').read_text())
for k, v in RES.items():
    print(f"{k}: MC_total = {v['mc_total']:.4f}  (bound {2**v['N']-1}),  "
          f"MC_tau[0:4] = {[round(x,3) for x in v['mc_tau'][:4]]}")""")

# =====================================================================
md(r"""## 2. Single qubit — fully analytic, $\mathrm{MC}=1$

With $N=1$ the mixture is one scalar $p=\Pr[\text{state }\lvert\psi_1\rangle]$
and the chain is a scalar **affine recursion**
$$q_t = a(x_t) + \beta(x_t)\,q_{t-1},\qquad
a(x)=\lvert\langle1\rvert U(x)\lvert0\rangle\rvert^2,\;\;
\beta(x)=d(x)-a(x),$$
where $d(x)$ is the same transition probability starting from the rotated
$\lvert\psi_1\rangle$ (so $\theta$ enters only through $d$). In the
linear-response regime ($\beta\approx\beta_0$ const, $a$ affine in $x$) this is
a first-order linear filter $q_t=\sum_k\beta_0^k\,a(x_{t-k})$, and a standard
identity gives

$$\mathrm{MC}_\mathrm{total}=\sum_\tau\frac{h_\tau^2}{\sum_k h_k^2}=1,
\qquad h_k=a_1\beta_0^{\,k},$$

**exactly 1, independent of $\beta_0$** — the decay rate only redistributes the
single unit of memory across delays. The numerics below confirm $\approx 1$.""")

code(r"""rng = np.random.default_rng(0)
x_seq = rng.uniform(-1, 1, 700)

def profile(N, params):
    rc = ExactRC(N, tau_max=RES[f'N{N}']['tau_max'], washout=RES[f'N{N}']['washout'])
    U_of_x, theta = rc._general_U(np.array(params))
    F = rc.features(U_of_x, theta, x_seq)
    mcs, tot = memory_capacity(F[rc.washout:], x_seq, washout=rc.washout,
                               max_delay=rc.tau_max, lam=1e-8, train_frac=0.5)
    return np.array(mcs), tot

mc1, tot1 = profile(1, RES['N1']['params'])
mc2, tot2 = profile(2, RES['N2']['params'])
print(f'N=1 optimum: MC_total = {tot1:.4f}   MC_tau = {np.round(mc1[:5],3)}')
print(f'N=2 optimum: MC_total = {tot2:.4f}   MC_tau = {np.round(mc2[:6],3)}')
print('(small excess over the integer bound is finite-sample bias of squared correlation)')""")

# =====================================================================
md(r"""## 3. Two qubits — $\mathrm{MC}=3$, a 3-step memory

The optimizer reaches $\mathrm{MC}\approx 3$ with a striking profile:
$\mathrm{MC}_0\approx\mathrm{MC}_1\approx\mathrm{MC}_2\approx 0.9$ and a sharp
drop afterwards — the two qubits recall the **last three inputs** almost
perfectly. The $(2^N-1)=3$-dimensional reservoir state is being used as three
independent memory channels.""")

code(r"""fig, ax = plt.subplots(figsize=(7.5, 4.2))
T1 = np.arange(len(mc1)); T2 = np.arange(len(mc2))
ax.bar(T2 - 0.18, mc2, width=0.36, color='C0', label=f'2 qubits (MC={tot2:.2f}, bound 3)')
ax.bar(T1 + 0.18, mc1, width=0.36, color='C3', label=f'1 qubit (MC={tot1:.2f}, bound 1)')
ax.set_xlabel(r'delay $\tau$'); ax.set_ylabel(r'MC$_\tau$')
ax.set_title('Optimized memory profile saturates the $2^N-1$ bound')
ax.set_xlim(-0.6, 9); ax.legend(); ax.grid(alpha=0.3, axis='y')
plt.tight_layout(); save_fig('01_optimal_mc_profiles'); plt.show()""")

# =====================================================================
md(r"""## 4. What does the optimal $U(x)$ look like?

### 4.1. The linear-systems picture

In the MC-optimal regime the input coupling is *weak* (MC is invariant to the
input gain, so the optimizer drives the reservoir in linear response). The
dynamics is then a 3-dimensional **linear** map on the observable vector
$m=(\langle Z_0\rangle,\langle Z_1\rangle,\langle Z_0Z_1\rangle)$,
$$m_t = A\,m_{t-1} + b\,x_t + \text{const},$$
and the classic result is $\mathrm{MC}_\mathrm{total} = $ number of
**controllable & observable modes** of $A$, at most its dimension $3$. The
eigenvalues of the input-free transition matrix $T_0=T(x{=}0)$ set *how* the
memory spreads over delays; the count of active modes sets the *total*. We
read them off below.""")

code(r"""def T0_eigs(N, params):
    rc = ExactRC(N)
    vp, wp, g, theta = rc.split(np.array(params))
    from scipy.linalg import expm
    V = expm(1j * rc._herm(vp)); W = expm(1j * rc._herm(wp))
    U0 = V @ W                                  # U(x=0)
    T0 = np.abs(U0 @ rc.rotated_basis(theta).T) ** 2
    return np.sort(np.abs(np.linalg.eigvals(T0)))[::-1], theta

ev2, th2 = T0_eigs(2, RES['N2']['params'])
print(f'N=2 optimum: theta = {th2:.3f}')
print(f'  |eig(T_0)| = {np.round(ev2,3)}  -> Perron mode (1) + 3 decaying modes')
print('  three modes inside the unit disk = three independent memory channels = MC 3')""")

md(r"""### 4.2. A transparent closed form: the Clifford-cycle delay line

The cleanest *interpretable* construction encodes $x$ into $\langle Z_0\rangle$
and applies the **period-3 Clifford** $G$ that cycles the three diagonal
observables,
$$Z_0\ \xrightarrow{G}\ Z_1\ \xrightarrow{G}\ Z_0Z_1\ \xrightarrow{G}\ Z_0,$$
i.e. the basis permutation $\lvert00\rangle\!\to\!\lvert00\rangle$,
$\lvert01\rangle\!\to\!\lvert10\rangle$, $\lvert10\rangle\!\to\!\lvert11\rangle$,
$\lvert11\rangle\!\to\!\lvert01\rangle$. Its $T_0$ is **exactly nilpotent**
($\{1,0,0,0\}$) — a perfect shift register. With just two scalar parameters
(input gain $c$, rotation $\theta$):""")

code(r"""I2 = np.eye(2, dtype=complex)
def Ry(t):
    c, s = np.cos(t/2), np.sin(t/2); return np.array([[c, -s], [s, c]], dtype=complex)
# period-3 Clifford G
perm = {0b00: 0b00, 0b01: 0b10, 0b10: 0b11, 0b11: 0b01}
G = np.zeros((4, 4), dtype=complex)
for src, dst in perm.items(): G[dst, src] = 1.0
def U_clifford(x, c): return G @ np.kron(Ry(np.pi/2 + c*x), I2)

rc2 = ExactRC(2, tau_max=15, washout=100)
# verify the operator cycle and the nilpotent T_0
Z0 = np.diag([1,1,-1,-1]).astype(complex); Z1 = np.diag([1,-1,1,-1]).astype(complex)
Z01 = np.diag([1,-1,-1,1]).astype(complex)
print('G cycles Z0->Z1->Z0Z1->Z0 :',
      np.allclose(G@Z0@G.conj().T, Z1) and np.allclose(G@Z1@G.conj().T, Z01)
      and np.allclose(G@Z01@G.conj().T, Z0))
T0c = np.abs(G @ np.kron(Ry(np.pi/2), I2) @ rc2.rotated_basis(2.0).T)**2
print('clifford |eig(T_0)| =', np.round(np.sort(np.abs(np.linalg.eigvals(T0c)))[::-1], 3))

best = (-1, None)
for c in [0.3, 0.5, 0.8, 1.0]:
    for theta in [0.6, 1.2, 2.0, 2.6]:
        F = rc2.features(lambda x, c=c: U_clifford(x, c), theta, x_seq)
        mcs, tot = memory_capacity(F[100:], x_seq, washout=100, max_delay=15,
                                   lam=1e-8, train_frac=0.5)
        if tot > best[0]: best = (tot, (c, theta, mcs))
tot_cl, (c_cl, th_cl, mc_cl) = best
print(f'\\nClifford-cycle best: c={c_cl}, theta={th_cl:.2f}, MC={tot_cl:.3f}  '
      f'MC_tau={np.round(mc_cl[:4],3)}')""")

md(r"""**The 2-tap surprise.** The Clifford cycle is a *perfect* shift at the
operator level, yet it delivers only $\mathrm{MC}=2$ ($\mathrm{MC}_0=
\mathrm{MC}_1=1$, $\mathrm{MC}_2\approx 0$). The reason is the protocol itself:
after the conditional rotation each trajectory is a **product** state, so the
correlation channel $\langle Z_0Z_1\rangle$ cannot independently carry
$x_{t-2}$ by simple cycling — the rotation scrambles the very correlation the
shift just created. The **third** unit of memory is only recovered by the
general optimum, which gives up the clean nilpotent shift (eigenvalues $0$) for
three *leaky* modes ($\lvert\lambda\rvert\approx0.5\text{–}0.7$) whose readout
is linearly combined to synthesize a sharp 3-tap recall. So:

* clean, interpretable, $\mathrm{MC}=2$  $\;\;\Leftrightarrow\;\;$ Clifford shift register;
* optimal $\mathrm{MC}=3$  $\;\;\Leftrightarrow\;\;$ three balanced leaky modes (found numerically).""")

# =====================================================================
md(r"""## 5. Three and four qubits — saturating (and approaching) the bound

For $N=3$ the general $U(x)=V\,\mathrm{diag}(e^{-ixg})\,W$ form has
$2\cdot(2^N)^2+2^N+1 = 137$ real parameters — far too many for a global search.
But full generality is unnecessary: a shallow **brick-wall circuit** — per-qubit
$SU(2)$ layers, nearest-neighbour $ZZ$ entanglers, a per-qubit input-encoding
layer $\bigotimes_i R_y(s_i x + o_i)$, and the conditional rotation $\theta$ —
has only $\sim\!44$ parameters and is expressive enough. A parallel multi-start
over depth $\in\{2,3\}$ and several seeds, each polished by L-BFGS-B, lands at
$\mathrm{MC}\approx 7$: the full $(2^3-1)$-dimensional reservoir state is used as
**seven near-independent delay taps**.

The heavy search is `python3 scripts/optimize_nqubit_rc.py n3` (cached in the
JSON). The number is then validated three independent ways by
`python3 scripts/verify_nqubit_rc.py 3`: (i) the exact MC is stable as the
sequence length grows to $2\times10^4$; (ii) a **from-scratch Monte-Carlo
trajectory simulation** — apply $U(x)$, sample a projective measurement, apply
the conditional rotation, repeat, pure states only — reproduces the exact
Z-correlator features as $1/\sqrt{\text{shots}}$; (iii) the linearised
input-driven map has 7 controllable modes.""")

code(r"""rec3 = RES['N3']
sa3 = StructuredAnsatz(3, depth=rec3['depth'], tau_max=rec3['tau_max'],
                       washout=rec3['washout'])
tot3, mc3 = sa3.mc(np.array(rec3['params']), x_seq)
mc3 = np.array(mc3)
d3 = rec3['diagnostics']
print(f"N=3 best: depth={rec3['depth']}, theta={sa3.unpack(np.array(rec3['params']))[2]:.3f}"
      f"  ->  MC_total = {tot3:.4f}   (bound 2^3-1 = 7)")
print(f"  MC_tau[0:8]          = {np.round(mc3[:8],3)}")
print(f"  long-seq (8000) MC   = {d3['mc_long']:.4f}   "
      f"controllable modes = {d3['ctrl_eff_rank']} / 7")
print(f"  T_0 |eig|            = {np.round(d3['T0_spectrum'],3)}")
print('  multi-start spread (top restarts):')
for r in sorted(rec3['all_runs'], key=lambda r: -r['mc_total'])[:6]:
    print(f"    depth={r['depth']} seed={r['seed']}   MC={r['mc_total']:.3f}")

# N=4 (stretch): the bound 15 is only partially reached
rec4 = RES['N4']
sa4 = StructuredAnsatz(4, depth=rec4['depth'], tau_max=rec4['tau_max'],
                       washout=rec4['washout'])
tot4, mc4 = sa4.mc(np.array(rec4['params']), x_seq)   # ~12 s (D=16)
mc4 = np.array(mc4); d4 = rec4['diagnostics']
print(f"\nN=4 best: depth={rec4['depth']}  ->  MC_total = {tot4:.4f}   (bound 15)")
print(f"  MC_tau[0:9]          = {np.round(mc4[:9],3)}")
print(f"  long-seq (8000) MC   = {d4['mc_long']:.4f}   "
      f"controllable modes = {d4['ctrl_eff_rank']} / 15")
print('  -> reaches ~85% of the bound: only 12 of 15 modes were excited; '
      'saturation gets harder as N grows.')""")

code(r"""fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 4.3))
# (left) optimized memory profiles for N = 1..4
for mc, tot, N, col in [(mc1, tot1, 1, 'C3'), (mc2, tot2, 2, 'C0'),
                        (mc3, tot3, 3, 'C2'), (mc4, tot4, 4, 'C1')]:
    axL.plot(np.arange(len(mc)), mc, 'o-', ms=4, color=col,
             label=f'N={N}  (MC={tot:.2f}, bound {2**N-1})')
axL.set_xlabel(r'delay $\tau$'); axL.set_ylabel(r'MC$_\tau$')
axL.set_xlim(-0.5, 12); axL.set_ylim(0, 1.05)
axL.set_title('Optimized memory profiles'); axL.legend(); axL.grid(alpha=0.3)
# (right) total MC vs the 2^N-1 bound
Ns = np.array([1, 2, 3, 4]); bound = 2**Ns - 1
mctot = np.array([tot1, tot2, tot3, tot4])
axR.plot(Ns, bound, 'k--s', label=r'bound $2^N-1$')
axR.plot(Ns, mctot, 'o-', color='C2', ms=8, label='optimized MC')
for n, b, m in zip(Ns, bound, mctot):
    axR.annotate(f'{m:.2f}', (n, m), textcoords='offset points', xytext=(6, -12))
axR.set_xticks(Ns); axR.set_xlabel('number of qubits $N$')
axR.set_ylabel(r'MC$_\mathrm{total}$')
axR.set_title('Saturates for N<=3; ~85% at N=4')
axR.legend(); axR.grid(alpha=0.3)
plt.tight_layout(); save_fig('02_mc_vs_bound_N1234'); plt.show()""")

# =====================================================================
md(r"""### 5.1. Exact capacity vs finite-shot accessibility — a crucial caveat

$\mathrm{MC}=7$ is an **infinite-shot** statement: the exact-MC machinery
propagates the *shot-averaged* reservoir state. Two independent checks
(`scripts/verify_nqubit_rc.py 3`) sharpen what that does and does not mean:

* **Exact MC is genuinely $\approx 7$** — stable as the sequence grows to
  $2\times10^4$ and as the ridge $\lambda\to 0$ (the $7.05$ at 700 samples is
  finite-sample bias that converges *down* to $6.997$). It is **not** a
  $\lambda\to 0$ overfitting artifact.
* **But the deep taps live in weakly-excited modes.** The controllability
  singular values span $[1,\,0.43,\,0.15,\,0.046,\,0.011,\,0.004,\,0.002]$ —
  three orders of magnitude. So with a larger ridge the MC drops (the weak modes
  are regularized away), and — decisively — a **from-scratch Monte-Carlo
  trajectory simulation** (pure states; apply $U(x)$, sample, collapse, rotate)
  reproduces the exact $Z$-correlator features as $1/\sqrt{\text{shots}}$, yet
  the MC recovered from *finite* shots stays far below 7 ($\approx 0.9$ at
  $3.2\times10^4$ shots). The deeper memory is buried in modes whose signal is
  swamped by shot noise.

**The lesson.** The $2^N-1$ bound is mathematically tight, but beyond the first
$\sim\!1\text{–}2$ delay taps the capacity is encoded in exponentially
weakly-coupled high-order correlators ($\langle Z_iZ_jZ_k\rangle$ …) and is
therefore **exponentially expensive to read out**. This is the same wall a
*physical* measured reservoir hits — and a second reason (beyond scrambling
dynamics) the Rydberg array sits at low realized MC.""")

code(r"""from verify_nqubit_rc import load_reservoir, exact_features
U_of_x, theta_v, Psi_v, OBS_v, rc_v, rec_v = load_reservoir(3)

# (a) exact MC is stable and ridge-robust at small lambda; drops at large lambda
xv = np.random.default_rng(7).uniform(-1, 1, 8000)
Fex = exact_features(U_of_x, Psi_v, OBS_v, xv)
print('exact MC (seq=8000) vs ridge:')
for lam in (1e-8, 1e-6, 1e-4):
    _, tot = memory_capacity(Fex[100:], xv, washout=100, max_delay=15,
                             lam=lam, train_frac=0.5)
    print(f'   lambda={lam:.0e}  ->  MC = {tot:.3f}')

# (b) finite-shot trajectory simulation: features -> exact, but MC stays low
D = 8; seq = 1200
xv2 = np.random.default_rng(11).uniform(-1, 1, seq)
Us = [U_of_x(x) for x in xv2]; OBST = OBS_v.T
Fex2 = exact_features(U_of_x, Psi_v, OBS_v, xv2)
shots_list = [1000, 4000, 16000, 64000]; mc_fs = []; rms_fs = []
rng = np.random.default_rng(2024)
for S in shots_list:
    psi = np.zeros((S, D), complex); psi[:, 0] = 1.0
    Fsum = np.zeros((seq, OBS_v.shape[0]))
    for t in range(seq):
        phi = psi @ Us[t].T; pr = np.abs(phi) ** 2; pr /= pr.sum(1, keepdims=True)
        c = (np.cumsum(pr, 1) < rng.random(S)[:, None]).sum(1); c = np.clip(c, 0, D - 1)
        Fsum[t] = OBST[c].sum(0); psi = Psi_v[c]
    Fmc = Fsum / S
    rms_fs.append(np.sqrt(np.mean((Fmc[100:] - Fex2[100:]) ** 2)))
    _, m = memory_capacity(Fmc[100:], xv2, washout=100, max_delay=15, lam=1e-6,
                           train_frac=0.5)
    mc_fs.append(m)
_, mc_ex = memory_capacity(Fex2[100:], xv2, washout=100, max_delay=15, lam=1e-6,
                           train_frac=0.5)
print(f'\nfinite-shot MC {[round(v,2) for v in mc_fs]}  vs exact {mc_ex:.2f}  (bound 7)')

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 4.2))
axA.loglog(shots_list, rms_fs, 'o-', color='C0', label='feature RMS error')
axA.loglog(shots_list, rms_fs[0] * np.sqrt(shots_list[0] / np.array(shots_list)),
           'k--', alpha=0.6, label=r'$\propto 1/\sqrt{S}$')
axA.set_xlabel('shots $S$'); axA.set_ylabel('RMS$(F_\\mathrm{shot}-F_\\mathrm{exact})$')
axA.set_title('Trajectory features converge to exact'); axA.legend(); axA.grid(alpha=0.3, which='both')
axB.semilogx(shots_list, mc_fs, 'o-', color='C0', label='finite-shot MC')
axB.axhline(mc_ex, ls='--', color='C2', label=f'exact MC = {mc_ex:.1f}')
axB.axhline(7, ls=':', color='k', label='bound 7')
axB.set_xlabel('shots $S$'); axB.set_ylabel(r'MC$_\mathrm{total}$')
axB.set_title('...yet finite-shot MC stays far below 7'); axB.legend(); axB.grid(alpha=0.3)
plt.tight_layout(); save_fig('03_exact_vs_finite_shot'); plt.show()""")

# =====================================================================
md(r"""### 5.2. Engineering *better* shot dependence

The fragility in 5.1 is a property of the **objective**, not the protocol:
maximizing the exact ($\lambda\to0$) MC rewards sharp delay taps placed in
exponentially weak modes. Change the objective and the reservoir changes
character. If we train the readout at a **larger ridge $\lambda$**, large-weight
weak-mode readouts are penalized, so the optimizer is forced to store memory in
*well-conditioned* modes — exactly the modes that survive a
$1/\sqrt{\text{shots}}$ noise floor. (We just sweep the training ridge in
`optimize_structured(..., lam=·)`; everything else is identical.)

This buys a clean Pareto trade-off. The exact-MC-optimal reservoir
($\lambda=10^{-8}$, exact MC $=7$) is almost unusable at finite shots, while a
finite-shot-aware optimum ($\lambda\approx10^{-4}$) gives up exact capacity
(exact MC $\approx5$) but delivers about **$4\times$ more *usable* memory**:
finite-shot MC $\approx4.4$ at $64$k shots versus $\approx1.1$ for the
exact-optimal reservoir, and it realizes $\sim\!90\%$ of its own exact capacity.
The takeaway: **optimize for the shot budget you actually have** — exact MC is
the wrong target for a real measured reservoir.
(Experiment: `python3 scripts/shot_robust_n3.py`.)""")

code(r"""SR = json.loads((REPO / 'scripts' / 'shot_robust_n3_result.json').read_text())
shots = np.array(SR['shots']); i64 = list(SR['shots']).index(64000)
res = sorted(SR['results'], key=lambda r: r['lam'])

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 4.3))
for r in res:
    base = r['lam'] <= 1e-7
    lab = ('exact-optimal (MC 7)' if base else
           f"train lam={r['lam']:.0e} (exact {r['exact_mc']:.1f})")
    axL.semilogx(shots, r['finite_shot_mc'], 'o-',
                 lw=3 if base else 1.6, color='C3' if base else None, label=lab)
axL.axhline(7, ls=':', color='k', alpha=0.5)
axL.set_xlabel('shots S'); axL.set_ylabel('finite-shot MC (realized)')
axL.set_title('Usable memory vs shot budget'); axL.legend(fontsize=7)
axL.grid(alpha=0.3, which='both')

ex = [r['exact_mc'] for r in res]; fs = [r['finite_shot_mc'][i64] for r in res]
axR.scatter(ex, fs, c=['C3' if r['lam'] <= 1e-7 else 'C0' for r in res], s=60, zorder=3)
for r, x, y in zip(res, ex, fs):
    tag = 'exact-opt' if r['lam'] <= 1e-7 else f"{r['lam']:.0e}"
    axR.annotate(tag, (x, y), textcoords='offset points', xytext=(6, -2), fontsize=7)
axR.set_xlabel('exact MC (infinite-shot)')
axR.set_ylabel('finite-shot MC @ 64k shots')
axR.set_title('Exact capacity is NOT usable capacity'); axR.grid(alpha=0.3)
plt.tight_layout(); save_fig('04_shot_robust_n3'); plt.show()

best = max(res, key=lambda r: r['finite_shot_mc'][i64])
print(f"best finite-shot MC @64k = {best['finite_shot_mc'][i64]:.2f} "
      f"at train lam={best['lam']:.0e} (exact MC {best['exact_mc']:.2f}); "
      f"exact-optimal reservoir gives only {res[0]['finite_shot_mc'][i64]:.2f}.")""")

# =====================================================================
md(r"""## 6. Connection to the Rydberg reservoir

This optimal $U(x)$ is exactly what a *physical* reservoir is trying — and
failing — to be. A single global Rydberg quench $e^{-i\tau H(\Omega,\Delta_0+s
u)}$ is a generic, scrambling unitary; its induced $T_0$ mixes fast (second
eigenvalue small), so it activates $\sim 1$ memory mode and lands at
$\mathrm{MC}\approx 0.1$, horizon $\sim 2$ — far below its $2^6-1=63$ ceiling
(see `notebooks/ricci_monzani.ipynb` Section 8 and the memory note
`rydberg-mc-horizon-limit`). The lesson from this sub-project:

* The protocol $U(x)$ + measure + conditional rotation can reach the full
  $2^N-1$ memory **if and only if** $U(x)$ is chosen so the induced linear map
  has $2^N-1$ active, slowly-decaying modes.
* Generic Hamiltonian quenches do not; engineered shift-register-like unitaries
  (the gate CNOT chain, or the Clifford cycle here) do — up to the correlation
  tap that the conditional rotation costs.
* The conditional rotation is a genuine resource (it sets the leak rates / mode
  eigenvalues) but also a constraint (its product-state collapse caps the
  correlation channels).

The $N=3$ result sharpens the lesson: the $2^N-1$ ceiling is reachable
(MC $1\to3\to7$ for $N=1\to2\to3$) **whenever** $U(x)$ is engineered so the
induced linear map has $2^N-1$ active, slowly-decaying modes — but a generic
global Rydberg quench activates only $\sim\!1$ of its $63$ available modes.

**Reproduce:** `python3 scripts/optimize_nqubit_rc.py` (N=1,2 general form) and
`python3 scripts/optimize_nqubit_rc.py n3` (N=3 structured search); validate with
`python3 scripts/verify_nqubit_rc.py 3`. All write/read
`scripts/optimal_nqubit_rc_result.json`.""")


# =====================================================================
nb = nbf.v4.new_notebook()
nb.cells = CELLS
nb.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                              'language': 'python'},
               'language_info': {'name': 'python', 'version': '3.10'}}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'optimal_2qubit_rc.ipynb')
with open(out, 'w') as f:
    nbf.write(nb, f)
print(f'wrote {out} with {len(CELLS)} cells')
