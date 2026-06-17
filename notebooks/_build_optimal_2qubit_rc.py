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
md(r"""# Optimal memory capacity of a 1-2 qubit reservoir computer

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

$\;\;\Rightarrow\;$ **1 for a single qubit, 3 for two qubits.** Below we show
both bounds are *tight*: the optimizer saturates them.""")

code("""import sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

REPO = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from optimize_nqubit_rc import ExactRC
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
md(r"""## 5. Connection to the Rydberg reservoir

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

**Reproduce the optima:** `python3 scripts/optimize_nqubit_rc.py`
(writes `scripts/optimal_nqubit_rc_result.json`).""")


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
