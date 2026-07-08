"""Reproduce the experiments and figures of the project note.

Generates, into ``--out`` (default ``figures/``):

  edges_<grid>.png        memory capacity (MC) and NARMA-2 error vs the three
                          control knobs (damping gamma, step time tau,
                          interaction C6) -- the order/chaos "edges".
  level_statistics.png    level-spacing ratio <r> vs interaction strength for
                          each grid (with symmetry-breaking disorder), against
                          the Poisson and GOE references. The 4x4 markers are
                          precomputed Chebyshev-filter points now known to be
                          biased (see below) -- do not use them as evidence.
  trajectory_validation.png  state-vector trajectory average vs the exact
                          density-matrix ensemble (classical-flip damping check).

Usage:
  python scripts/reproduce.py --what all --grid 2x2
  python scripts/reproduce.py --what levelstats --grids 2x2,3x3
  python scripts/reproduce.py --what edges --grid 3x3 --steps 600   # slower

Engine notes: the edge scans use the exact density-matrix DampedReservoir,
feasible to ~3x3 (9 sites). Level statistics use the full spectrum at 2x2/3x3.
The 4x4 overlay points were precomputed with the Chebyshev interior filter
(level_spacing_ratio_chebyshev), which is now known to be biased toward the GOE
value by Ritz/filter errors of order the mean level spacing -- it emits a
UserWarning at runtime (see rydberg_qrc/diagnostics.py) -- so the 4x4 markers
here, and the 4x4 points saved in notebooks/level_statistics.npz, should be
considered invalid. Passing 4x4 in --grids does NOT recompute them: 4x4 is
ignored and the precomputed markers are always overlaid (labelled as biased).
The state-vector TrajectoryReservoir scales to 4x4 for trajectory sampling; see
the note.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rydberg_qrc.damped import DampedReservoir
from rydberg_qrc.trajectory import TrajectoryReservoir
from rydberg_qrc.hamiltonian import RydbergHamiltonian
from rydberg_qrc.diagnostics import (level_spacing_ratio,
                                     level_spacing_ratio_chebyshev, POISSON, GOE)
from rydberg_qrc.tasks import narma
from rydberg_qrc.train import memory_capacity, task_nmse


# Precomputed 4x4 bulk level-spacing ratio (Chebyshev interior filter, with
# symmetry-breaking disorder, seed 0; each point ~18 min single-threaded, hence
# stored rather than recomputed). KNOWN BIASED, kept only so the historical
# overlay stays reproducible: the filter's Ritz/edge errors are of order the
# mean level spacing, pinning <r> near the GOE value 0.536 regardless of the
# true statistics (these points sit flat at 0.535-0.548 while the exact 2x2/3x3
# curves fall to ~0.31-0.38) -- level_spacing_ratio_chebyshev warns at runtime;
# see rydberg_qrc/diagnostics.py. For a valid 4x4 point use
# level_spacing_ratio_interior (shift-invert) where memory permits.
PRECOMPUTED_4x4 = ([0.5, 2.0, 20.0], [0.548, 0.535, 0.547])


def parse_grid(s):
    n, m = s.lower().split("x")
    return int(n), int(m)


def _evaluate(res, u, y, washout, max_delay=6):
    X = res.run(u, washout=washout)
    _, mc = memory_capacity(X, u, washout, max_delay=max_delay)
    return mc, task_nmse(X, y, washout=washout)


def fig_edges(grid, out, steps, washout=50, seed=0):
    n, m = grid
    rng = np.random.default_rng(seed)
    u = 0.5 * rng.random(steps)
    y = narma(u, order=2)
    base = dict(n=n, m=m, a=1.0, b=1.2, omega0=1.0, delta0=0.5, input_scale=2.0)
    scans = [
        ("damping $\\gamma$", "gamma", [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7],
         lambda v: DampedReservoir(C6=4.0, tau=1.0, gamma=v, **base)),
        ("step time $\\tau$", "tau", [0.1, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0],
         lambda v: DampedReservoir(C6=4.0, tau=v, gamma=0.1, **base)),
        ("interaction $C_6$", "C6", [0.0, 0.5, 2.0, 4.0, 8.0, 20.0, 60.0],
         lambda v: DampedReservoir(C6=v, tau=1.0, gamma=0.1, **base)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (xlabel, _key, values, make) in zip(axes, scans):
        mc, nmse = [], []
        for v in values:
            a, b = _evaluate(make(v), u, y, washout)
            mc.append(a); nmse.append(b)
        ax.plot(values, mc, "o-", color="C0", label="MC")
        ax.set_xlabel(xlabel); ax.set_ylabel("memory capacity", color="C0")
        ax.tick_params(axis="y", labelcolor="C0")
        ax2 = ax.twinx()
        ax2.plot(values, nmse, "s--", color="C3", label="NARMA2 NMSE")
        ax2.set_ylabel("NARMA-2 NMSE", color="C3")
        ax2.tick_params(axis="y", labelcolor="C3")
    fig.suptitle(f"Performance edges ({n}x{m} grid)")
    fig.tight_layout()
    path = os.path.join(out, f"edges_{n}x{m}.png")
    fig.savefig(path, dpi=140); plt.close(fig)
    print("wrote", path)


def level_curve(n, m, C6_values, disorder=0.5, omega=1.0, delta=0.5,
                seed=0, n_levels=400, target_gaps=4000):
    """Mean level-spacing ratio <r> vs interaction for one grid.

    Small grids use the full spectrum (averaged over enough disorder
    realizations for statistics); large grids (>8192 states, e.g. 4x4) use the
    Chebyshev-filtered interior block, which is matvec-only (no factorization,
    no dense matrix) and needs one realization since a single spectrum already
    supplies thousands of levels. WARNING: the Chebyshev <r> estimate is biased
    toward the GOE value (level_spacing_ratio_chebyshev warns at runtime; see
    rydberg_qrc/diagnostics.py) -- the large-grid branch is retained for
    reproducibility of the old overlay only, not for new results.
    """
    dim = 2 ** (n * m)
    use_interior = dim > 8192
    n_real = 1 if use_interior else max(1, int(np.ceil(target_gaps / dim)))
    if use_interior:
        print(f"  {n}x{m}: Chebyshev interior filter (dim {dim}, n_levels={n_levels})")
    rng = np.random.default_rng(seed)
    means = []
    for C6 in C6_values:
        H = RydbergHamiltonian(n, m, 1.0, 1.0, C6)
        rs = []
        for _ in range(n_real):
            eps = disorder * (2 * rng.random(H.num_sites) - 1)   # breaks symmetry
            Hd = H.matrix(omega, delta) + sum(e * H.n_op[i]
                                              for i, e in enumerate(eps))
            rs.append(level_spacing_ratio_chebyshev(Hd, n_levels=n_levels, seed=seed)
                      if use_interior else level_spacing_ratio(Hd))
        means.append(np.nanmean(rs))
    return np.array(means)


def fig_level_statistics(grids, out, n_C6=14, seed=0, extra_points=None):
    """Plot <r> vs interaction for ``grids``; ``extra_points`` overlays
    precomputed markers as ``{label: (C6_array, r_array)}`` (e.g. a sparse 4x4
    scan computed separately, so the costly run is not repeated)."""
    C6_values = np.geomspace(0.2, 200, n_C6)
    fig, ax = plt.subplots(figsize=(6, 4))
    saved = {"C6": C6_values}
    for n, m in grids:
        means = level_curve(n, m, C6_values, seed=seed)
        ax.semilogx(C6_values, means, "o-", label=f"{n}x{m}")
        saved[f"{n}x{m}"] = means
    for label, (xs, rs) in (extra_points or {}).items():
        ax.semilogx(xs, rs, "D", ms=8, label=label)
        saved[label + "_C6"] = np.asarray(xs)
        saved[label] = np.asarray(rs)
    ax.axhline(POISSON, ls=":", color="gray"); ax.text(0.25, POISSON + 0.005, "Poisson")
    ax.axhline(GOE, ls=":", color="k"); ax.text(0.25, GOE + 0.005, "GOE")
    ax.set_xlabel("interaction $C_6$ (a.u.)"); ax.set_ylabel(r"$\langle r \rangle$")
    ax.set_title("Level-spacing ratio vs interaction (with disorder)")
    ax.legend(); fig.tight_layout()
    np.savez(os.path.join(out, "level_statistics.npz"), **saved)  # persist data
    path = os.path.join(out, "level_statistics.png")
    fig.savefig(path, dpi=140); plt.close(fig)
    print("wrote", path)


def fig_trajectory_validation(out, steps=60, shots=4000, seed=0):
    kw = dict(n=2, m=2, a=1.0, b=1.2, C6=4.0, tau=1.0, omega0=1.0,
              delta0=0.5, input_scale=2.0)
    u = np.random.default_rng(seed).random(steps)
    exact = DampedReservoir(gamma=0.2, **kw).run(u)[:, 1:5]
    traj = TrajectoryReservoir(damp_prob=0.2, **kw).run_mean(
        u, n_shots=shots, rng=np.random.default_rng(seed + 1))[:, 1:5]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.scatter(exact.ravel(), traj.ravel(), s=8, alpha=0.5)
    ax.set_xlabel(r"exact density matrix $\langle n_i \rangle$")
    ax.set_ylabel(f"trajectory average ({shots} shots)")
    ax.set_title("Classical-flip damping = amplitude damping")
    fig.tight_layout()
    path = os.path.join(out, "trajectory_validation.png")
    fig.savefig(path, dpi=140); plt.close(fig)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--what", default="all",
                   choices=["all", "edges", "levelstats", "trajectory"])
    p.add_argument("--grid", default="2x2", help="grid for edge scans, e.g. 3x3")
    p.add_argument("--grids", default="2x2,3x3",
                   help="grids to recompute for level statistics; '4x4' is "
                        "ignored (never recomputed) -- the biased precomputed "
                        "Chebyshev 4x4 markers are always overlaid instead "
                        "(see module docstring)")
    p.add_argument("--steps", type=int, default=800, help="input length for edges")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.what in ("all", "edges"):
        fig_edges(parse_grid(args.grid), args.out, args.steps)
    if args.what in ("all", "levelstats"):
        # Recompute the small-grid curves; overlay the precomputed 4x4 Chebyshev
        # points, which are known biased toward GOE (see PRECOMPUTED_4x4).
        grids = [parse_grid(g) for g in args.grids.split(",") if g != "4x4"]
        fig_level_statistics(grids, args.out,
                             extra_points={"4x4 (Chebyshev, biased)": PRECOMPUTED_4x4})
    if args.what in ("all", "trajectory"):
        fig_trajectory_validation(args.out)


if __name__ == "__main__":
    main()
