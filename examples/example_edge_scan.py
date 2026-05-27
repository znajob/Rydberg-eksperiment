"""Map the reservoir's performance "edges" by scanning its control knobs.

For each regime we report short-term memory capacity (MC), NARMA-2 error (NMSE),
and the Hamiltonian level-spacing ratio <r> (Poisson ~0.39 integrable,
GOE ~0.54 chaotic). Following Kobayashi & Motome (PRL 2026), tasks that need
memory favour the non-chaotic side, tasks that need nonlinearity the chaotic
side; the optimum sits at the edge. At four superatoms these are soft crossovers.

Run from the repository root:  python examples/example_edge_scan.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rydberg_qrc.damped import DampedReservoir
from rydberg_qrc.diagnostics import level_spacing_ratio
from rydberg_qrc.tasks import narma
from rydberg_qrc.train import memory_capacity, task_nmse


def evaluate(res, u, y_narma, washout=50, max_delay=6):
    X = res.run(u, washout=washout)
    _, mc = memory_capacity(X, u, washout, max_delay=max_delay)
    nmse = task_nmse(X, y_narma, washout=washout)
    r = level_spacing_ratio(res.H.matrix(res.omega0, res.delta0))
    return mc, nmse, r


def main():
    rng = np.random.default_rng(0)
    u = 0.5 * rng.random(1500)            # input in [0, 0.5] (NARMA-safe)
    y = narma(u, order=2)
    base = dict(n=2, m=2, a=1.0, b=1.2, omega0=1.0, delta0=0.5, input_scale=2.0)

    def show(title, header, rows):
        print(f"\n{title}")
        print(f"  {header:>10}   MC     NARMA2-NMSE   <r>")
        for label, (mc, nmse, r) in rows:
            print(f"  {label:>10}   {mc:5.2f}   {nmse:10.3f}   {r:.3f}")

    show("TEMPORAL edge -- step time tau (C6=4, gamma=0.1)", "tau",
         [(f"{tau}", evaluate(DampedReservoir(C6=4.0, tau=tau, gamma=0.1, **base), u, y))
          for tau in [0.1, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0]])

    show("PARAMETRIC edge -- interaction C6 (tau=1, gamma=0.1)", "C6",
         [(f"{C6}", evaluate(DampedReservoir(C6=C6, tau=1.0, gamma=0.1, **base), u, y))
          for C6 in [0.0, 0.5, 2.0, 4.0, 8.0, 20.0, 60.0]])

    show("DISSIPATIVE edge -- damping gamma (tau=1, C6=4)", "gamma",
         [(f"{g}", evaluate(DampedReservoir(C6=4.0, tau=1.0, gamma=g, **base), u, y))
          for g in [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7]])


if __name__ == "__main__":
    main()
