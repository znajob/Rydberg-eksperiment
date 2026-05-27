import numpy as np

from rydberg_qrc.hamiltonian import RydbergHamiltonian
from rydberg_qrc.evolution import propagate_constant, propagate
from rydberg_qrc.observables import rydberg_populations
from rydberg_qrc.operators import ground_state


def test_single_atom_rabi():
    # One site, resonant drive: P_r(t) = sin^2(Omega t / 2).
    H = RydbergHamiltonian(1, 1, 1.0, 1.0, 1.0)
    omega = 1.7
    psi0 = ground_state(1)
    for t in [0.3, 1.1, 2.5]:
        psi = propagate_constant(psi0, H.matrix(omega, 0.0), t)
        pr = rydberg_populations(psi, H)[0]
        assert np.isclose(pr, np.sin(omega * t / 2) ** 2, atol=1e-9)


def test_norm_conservation():
    H = RydbergHamiltonian(2, 2, 1.0, 1.5, 3.0)
    psi = propagate_constant(ground_state(4), H.matrix(1.0, 0.4), 2.3)
    assert np.isclose(np.vdot(psi, psi).real, 1.0, atol=1e-10)


def test_rydberg_blockade_suppresses_double_excitation():
    # Two close atoms (large V), resonant drive: |rr> population stays small,
    # bounded by ~(Omega/V)^2.
    H = RydbergHamiltonian(1, 2, 1.0, 0.3, 1.0)  # spacing b=0.3 -> V = 1/0.3^6 ~ 1372
    omega = 1.0
    V = H.V[0, 1]
    psi = propagate_constant(ground_state(2), H.matrix(omega, 0.0), 1.0)
    p_rr = abs(psi[3]) ** 2  # |rr> is index 3 for two sites
    assert p_rr < 5 * (omega / V) ** 2


def test_constant_vs_ode_solver_agree():
    H = RydbergHamiltonian(2, 2, 1.0, 1.0, 2.0)
    M = H.matrix(1.0, 0.3)
    t = 1.4
    psi0 = ground_state(4)
    psi_exp = propagate_constant(psi0, M, t)
    psi_ode = propagate(psi0, lambda _t: M, [0.0, t])[-1]
    assert np.allclose(psi_exp, psi_ode, atol=1e-7)
