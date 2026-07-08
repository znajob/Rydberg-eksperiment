# Rydberg Quantum Reservoir Computing

Closed-system simulation of quantum reservoir computing with a driven
Rydberg-atom grid. The reservoir is the driven Rydberg Ising model on an
`n x m` grid; the current focus is the experimentally relevant `2x2` case
(four traps on a rectangle).

The accompanying note (`note/qrc_rydberg_note.tex`) develops the physics and
the experimental setup this code targets.

## Model

In the rotating frame (`hbar = 1`), with a global drive `Omega(t)` and detuning
`Delta(t)`,

```
H(t) = (Omega/2) sum_i sx_i  -  Delta sum_i n_i  +  sum_{i<j} V_ij n_i n_j,
       V_ij = C6 / r_ij^6 .
```

This is the Hamiltonian of Bernien et al., Nature **551**, 579 (2017), Eq. 1.
Lindblad dissipation is **not** implemented yet (planned), and the grid is
general but validated at `n = m = 2`.

### Each trap is a superatom

In this experiment every trap holds `N ~ 100-200` atoms. In the
single-excitation blockade limit a cloud behaves as a two-level **superatom**
with collective Rabi frequency `sqrt(N) * Omega` (Dudin et al., Nature Physics
**8**, 790 (2012); Honer et al., PRL **107**, 093601 (2011)). The four `2x2`
sites are therefore superatoms, and `RydbergReservoir.from_physical(n_atoms=...)`
applies the `sqrt(N)` enhancement.

## Feasible parameters (from `cite/`)

Defined and documented in `rydberg_qrc/parameters.py`.

| Quantity | Value / range | Source |
|---|---|---|
| Rydberg state | `\|70 S_1/2>` (and higher n) | Bernien 2017 |
| `\|C6\| / 2pi` | `6.47e5 MHz um^6` (Cs 70S; `3.69e6` at 81S) | ARC (Rb 70S cross-check: `8.6e5`, Bernien fit) |
| Single-atom `Omega / 2pi` | `~2 MHz` (up to ~5 MHz) | Bernien 2017 / Dudin 2012 |
| `Delta / 2pi` | tunable, `~ +/- 20 MHz` | Bernien 2017 |
| Trap spacing `a, b` | `2.87 - 23 um` (blockade-relevant `3-9 um`) | Bernien 2017 |
| Blockade radius `R_b` | `~9 um` at `Omega/2pi = 2 MHz` | Bernien 2017 |
| Atoms per trap `N` | `100 - 200` (=> `sqrt(N) ~ 10-14`) | this experiment |
| Step / quench time `tau` | `0.1 - 1 us` | Bernien / Dudin |
| Coherence time | `<~ 2 us` (motional), set by setup | Dudin 2012 |

**Units convention.** Internally the Hamiltonian is in angular rates (rad/us)
and time in us, so the propagator is `exp(-i H t)` with no extra `2*pi`;
distances are in um. `from_physical(...)` accepts MHz / um / us and converts.

## Layout

```
rydberg_qrc/
  operators.py     single-site operators + many-body embedding
  geometry.py      grid positions, distances, V_ij = C6 / r^6
  hamiltonian.py   RydbergHamiltonian: builds H(Omega, Delta)
  evolution.py     unitary propagation (exp(-iHt) and ODE solver)
  observables.py   populations, <n_i n_j>, feature vectors
  reservoir.py     RydbergReservoir: closed dynamics + windowed restart
                   (probe_last for sparse late multiplexing; delta_local)
  feedback.py      MeasurementFeedbackReservoir: trajectory + (Omega,Delta) feedback
  damped.py        DampedReservoir: density-matrix engine (exact, <= ~3x3)
  trajectory.py    TrajectoryReservoir: state-vector trajectory + classical
                   damping; sparse Hamiltonian -> scales to 4x4; record='raw'
  weak.py          WeakMeasurementReservoir: partial-retrieval (weak
                   measurement) trajectory engine -- the hardware-native cycle
  baselines.py     classical digitizer null + lag register (MANDATORY
                   comparison for any benchmark; see module docstring)
  channels.py      density-matrix channels (coherent, amplitude damping, dephasing)
  observables.py   populations, <n_i n_j>, feature vectors
  diagnostics.py   level-spacing ratio <r> (Poisson / GOE / GUE)
  tasks.py         NARMA-p benchmark
  train.py         ridge readout, NRMSE, memory capacity, task NMSE
  parameters.py    feasible physical constants (from cite/)
tests/             pytest suite (71 tests)
examples/          example_2x2.py, example_edge_scan.py
scripts/           reproduce.py (regenerates all figures)
```

### Engines and scaling

| Engine | State | Scales to | Use |
|---|---|---|---|
| `RydbergReservoir` | state vector | large | closed dynamics, windowed memory |
| `MeasurementFeedbackReservoir` | state vector | large | trajectory + control feedback |
| `TrajectoryReservoir` | state vector (+ sparse H) | **4x4** | trajectory + classical-flip damping |
| `WeakMeasurementReservoir` | state vector | dense (2x2) | **hardware-native**: partial retrieval, run continues |
| `DampedReservoir` | density matrix | ~3x3 | exact ensemble reference |

`WeakMeasurementReservoir` is the recommended experimental cycle: a weak
global read pulse of strength `eta` (Kraus pair `K0 = diag(1, sqrt(1-eta))`,
`K1 = sqrt(eta)|g><r|`) records a click and lets the run continue — no
conditional re-preparation, no site addressing. `eta` is simultaneously the
readout and the fading-memory knob (the ensemble average is exact per-site
amplitude damping with `gamma = eta`); `ensemble_reference()` provides the
exact CPTP validation target. The `flip`/`rotate` resets of
`TrajectoryReservoir` are idealized reference models: a feasibility analysis
(retrieval readout maps `|r> -> |g>` regardless of the 6-25%-efficient click
record; collective-Rabi dephasing at n~81 spoils conditional superposition
prep) rates them hard/infeasible on this platform. When simulating `flip`,
use `record='raw'` — recording post-flip bits attenuates the signal by
`(1-gamma)` and understates the scheme.

The trajectory picture needs only a **state vector**: measurement collapses to a
configuration and damping is a **classical bit flip** (`|r> -> |g>` with prob
`gamma`), which equals amplitude damping on the post-measurement populations.
The density matrix (4x4 ~ 68 GB) is the exact small-grid reference only.

### Reproducing the figures

```
python scripts/reproduce.py --what all --grids 2x2,3x3   # -> figures/
```
Produces the edge scans (MC + NARMA vs gamma, tau, C6), the level-statistics
plot (<r> vs interaction, with symmetry-breaking disorder), and the
trajectory-vs-density-matrix validation.

**Level statistics scale further than the dynamics** (they need only the static
spectrum). 2x2/3x3 use full diagonalization. **WARNING:** the 4x4 route via
`level_spacing_ratio_chebyshev` (Jackson-Chebyshev interior filter) is
quantitatively **unreliable for spacing statistics**: Ritz errors and spurious
levels of order the mean spacing pin `<r>` near the GOE value regardless of
the true statistics — the saved 4x4 points in `notebooks/level_statistics.npz`
are flat at 0.535-0.548 across the whole C6 range while the exact 2x2/3x3
curves fall to 0.31-0.38, and should be considered invalid. Recompute 4x4
points with `level_spacing_ratio_interior` (shift-invert, exact interior
eigenvalues) where memory permits; the filtered eigenvalues remain fine for
density-of-states purposes.

## Usage

```python
from rydberg_qrc import RydbergReservoir, windowed_target
from rydberg_qrc.train import ridge_fit, predict, nrmse

res = RydbergReservoir.from_physical(a_um=8.0, b_um=9.0, omega_mhz=2.0,
                                     tau_us=0.1, n_atoms=150)
X = res.run_windowed(inputs, window=5, multiplex=True)   # restart protocol
```

### Memory: continuous vs. restart

A closed (unitary) reservoir has **no fading memory** — with no dissipation,
information about each input is scrambled across the unbounded history with no
decay, so a linear readout cannot isolate recent inputs (`run` gives NRMSE ~ 1
for delayed recall). The **restart protocol** (`run_windowed`) resets the
system and replays the last `window` inputs, giving a finite, well-defined
memory; with temporal multiplexing the in-window inputs are recovered with
NRMSE well below 0.1. Intrinsic fading memory will arrive with the Lindblad
extension.

### Measurement feedback / trajectory picture

`MeasurementFeedbackReservoir` implements the experiment's native scheme: measure
all occupations each step, then restart conditioned on the outcome (choose the
next `Omega/Delta`, optionally re-prepare the measured configuration). A run is a
stochastic trajectory (`run_trajectory`); the ensemble average (`run_ensemble`)
is a discrete-time dephasing master equation, i.e. an input-driven Markov chain
`p_{k+1} = T(u_k) p_k` with `T[c,c'] = |<c'|U(u)|c>|^2`.

**Caveat (important).** Measuring at *every* step is the maximally dissipative
limit: `T = |U|^2` is doubly stochastic, so the distribution relaxes to uniform,
single-time means `<n_i> -> 1/2` lose input dependence, and delayed information
hides in high-order multi-time correlations (exponentially many shots). Scalar
`(Omega, Delta)` feedback breaks the degeneracy but is a low-capacity memory
channel. Treat the measurement rate as a tunable dissipation knob — measure
infrequently/partially, or use the windowed protocol above.

## Tests / example

```
pip install -r requirements.txt    # numpy, scipy
python -m pytest                   # 71 tests
python examples/example_2x2.py     # memory profile with feasible parameters
```

## Benchmark hygiene (read before quoting numbers)

Lessons from an adversarial audit of this repo's own studies:

1. **Classical null is mandatory.** With free classical post-processing (lag
   registers, feature products) and a classically known input, a
   sample-and-hold Bernoulli digitizer (`rydberg_qrc.baselines`) saturates
   delayed-recall MC and solves NARMA-2 at budgets where every quantum scheme
   here fails — such benchmarks rank encoder SNR, not reservoir memory.
   Report the null's score, at the same shot budget and with the same
   post-processing, next to every reservoir score.
2. **Select hyperparameters on a validation split**, never on the test tail.
   The Santa Fe verify/robustness scripts used to select `(k, lambda)` on the
   test set (optimism ~0.10-0.15 NMSE); they are fixed, and result JSONs
   generated before the fix are stale.
3. **`memory_capacity` includes the delay-0 term**; Jaeger's MC starts at
   delay 1. State the convention when reporting.
4. **Match the input swing to the drive** (`input_scale`): a [0, 0.2] input on
   the default scales under-drives the reservoir ~5x and makes NARMA-2
   shot-noise-blind at any realistic budget.
5. **Break the square's symmetry** (per-site `delta_local` ladder, or a
   rectangle): on the symmetric square all four `<n_i>` coincide and the pair
   correlators collapse to 2 values; a static ladder raises feature rank
   15 -> 46 of 55 and improves exact NARMA-2 ~17x.
6. **Probe late, probe sparsely** (`run_windowed(..., probe_last=2..3)`): each
   in-window probe time is its own destructive sequence set; the last 2-3
   probes keep 89-96% of MC at 40-60% of the cost.

## Edges / operating regimes

`examples/example_edge_scan.py` maps short-term memory capacity (MC), NARMA-2
error, and the level-spacing ratio `<r>` across three tunable "edges"
(Kobayashi & Motome, PRL 2026): **temporal** (step time `tau`), **parametric**
(interaction `C6` / `V/Omega`), and **dissipative** (damping `gamma`). Each
shows a soft performance optimum; the dissipative one is sharpest (`MC ~ 0` at
`gamma = 0`, optimal near `gamma ~ 0.1`). Tasks needing memory favour the
non-chaotic side, those needing nonlinearity the chaotic side.

## Roadmap

- [x] Controllable amplitude damping (Rydberg decay) for tunable fading memory.
- [x] Benchmark tasks: NARMA; memory capacity; level-statistics diagnostic.
- [x] State-vector trajectory engine with classical-flip damping + sparse
      Hamiltonian (scales to 4x4).
- [ ] Classical-map feedback (tunable edge of chaos) + quantum-bypass baseline.
- [ ] Multi-level clouds (partial blockade, beyond the two-level superatom).
- [ ] Mackey-Glass chaotic forecasting; partial-measurement scans.
