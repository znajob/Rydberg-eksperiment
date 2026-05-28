"""Unitary (closed-system) time evolution.

Lindblad dissipation is intentionally not implemented yet; the master-equation
generalisation will live alongside these routines later.
"""

import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply
from scipy.integrate import solve_ivp


def propagate_constant(psi, H, t):
    """Evolve ``psi`` under a time-independent Hamiltonian ``H`` for time ``t``.

    Computes the action ``exp(-i H t) psi`` directly via
    ``scipy.sparse.linalg.expm_multiply`` -- the dense matrix exponential is
    never formed. Works for sparse or dense ``H``; the scaling drops from
    O(D^3) (forming exp) to O(matvec_count * D^2), which is ~17x faster
    already at D=512 (3x3 grid) and is the only viable route for the 4x4
    sparse case.
    """
    return expm_multiply((-1j * t) * H, psi)


def propagator(H, t):
    """Return the unitary ``U = exp(-i H t)`` for a constant Hamiltonian."""
    return expm(-1j * H * t)


def unitary_eigh(H, t):
    """Unitary ``exp(-i H t)`` for Hermitian ``H`` via eigendecomposition.

    Faster than a general matrix exponential for dense Hermitian matrices.
    """
    E, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * E * t)) @ V.conj().T


def evolve_state(psi, H, t):
    """Evolve a state vector ``exp(-i H t) psi`` via the Krylov action only.

    Alias of :func:`propagate_constant`; kept for the descriptive name in code
    paths that work with sparse Hamiltonians.
    """
    return expm_multiply((-1j * t) * H, psi)


def propagate(psi0, H_func, times, **solver_kwargs):
    """Evolve ``psi0`` under a time-dependent Hamiltonian ``H_func(t)``.

    Integrates the Schrodinger equation ``i d/dt psi = H(t) psi`` over
    ``times`` (the first entry is the initial time) and returns the states at
    every requested time as a ``(len(times), dim)`` array.
    """
    psi0 = np.asarray(psi0, dtype=complex)

    def rhs(t, y):
        return -1j * (H_func(t) @ y)

    opts = dict(rtol=1e-9, atol=1e-11, method="DOP853")
    opts.update(solver_kwargs)
    sol = solve_ivp(rhs, (times[0], times[-1]), psi0, t_eval=times, **opts)
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")
    return sol.y.T
