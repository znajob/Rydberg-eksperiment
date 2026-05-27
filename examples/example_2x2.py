"""2x2 Rydberg quantum reservoir demo with feasible experimental parameters.

The four traps sit on an a x b rectangle. Each trap holds N ~ 100-200 atoms;
in the single-excitation blockade limit a cloud acts as a two-level superatom
with collective Rabi sqrt(N) * Omega (Dudin 2012, Honer 2011). Interactions and
the blockade radius use the |70 S_{1/2}> coefficient fit from Bernien (2017).

Because the closed (unitary) system has no fading memory, we use the restart
protocol with temporal multiplexing: inputs inside the window are recoverable,
inputs outside it are not. Fading memory will come with the Lindblad extension.

Run from the repository root:

    python examples/example_2x2.py
"""

import os
import sys

import numpy as np

# Allow running directly (python examples/example_2x2.py) without installation.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rydberg_qrc import RydbergReservoir, windowed_target
from rydberg_qrc.train import ridge_fit, predict, nrmse


def main():
    rng = np.random.default_rng(42)

    reservoir = RydbergReservoir.from_physical(
        n=2, m=2,
        a_um=8.0, b_um=9.0,     # rectangle edges (~ blockade radius)
        state="70S",            # van der Waals coefficient
        omega_mhz=2.0,          # single-atom Rabi frequency
        delta0_mhz=1.0,         # bias detuning
        input_scale_mhz=3.0,    # detuning input swing
        tau_us=0.1,             # quench time per input step
        n_atoms=150,            # atoms per trap -> collective Rabi sqrt(N) Omega
        encode="delta",
    )

    two_pi = 2 * np.pi
    iu = np.triu_indices(reservoir.num_sites, 1)
    print(f"sites = {reservoir.num_sites}, Hilbert dim = {reservoir.H.dim}")
    print(f"collective Rabi Omega_N/2pi = {reservoir.omega0 / two_pi:.1f} MHz")
    print(f"blockade radius R_b = {(reservoir.H.C6 / reservoir.omega0) ** (1/6):.1f} um")
    print("pairwise V_ij/2pi (MHz):",
          np.array2string(reservoir.H.V[iu] / two_pi, precision=2))

    # Short-term memory profile via the restart protocol.
    u = rng.random(1200)
    W = 5
    X = reservoir.run_windowed(u, window=W, multiplex=True)
    ntr = len(X) // 2

    print(f"\nRestart window W = {W}, design matrix {X.shape}")
    print("Short-term memory (NRMSE vs delay):")
    for delay in range(0, W + 1):
        y = windowed_target(u, W, delay)
        w = ridge_fit(X[:ntr], y[:ntr], lam=1e-8)
        err = nrmse(y[ntr:], predict(X[ntr:], w))
        tag = "" if delay < W else "  <- outside window"
        print(f"  delay {delay}:  NRMSE = {err:.4f}{tag}")


if __name__ == "__main__":
    main()
