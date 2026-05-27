"""Unitary (closed-system) time evolution.

Lindblad dissipation is intentionally not implemented yet; the master-equation
generalisation will live alongside these routines later.
"""

import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp


def propagate_constant(psi, H, t):
    """Evolve ``psi`` under a time-independent Hamiltonian ``H`` for time ``t``.

    Uses a dense matrix exponential, ``exp(-i H t)``. This is the natural
    primitive for piecewise-constant (per-step) reservoir driving.
    """
    return expm(-1j * H * t) @ psi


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
    """Evolve a state vector ``exp(-i H t) psi``.

    Uses a Krylov action (``expm_multiply``) when ``H`` is sparse -- which never
    forms the dense propagator, so it scales to large grids -- and a dense
    matrix exponential otherwise.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import expm_multiply

    if sp.issparse(H):
        return expm_multiply(-1j * t * H, psi)
    return expm(-1j * H * t) @ psi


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
