import numpy as np

from rydberg_qrc import channels as ch
from rydberg_qrc.damped import DampedReservoir
from rydberg_qrc.train import memory_capacity


def test_amplitude_damping_is_trace_preserving():
    K0, K1 = ch.amplitude_damping_kraus_2x2(0.3)
    assert np.allclose(K0.conj().T @ K0 + K1.conj().T @ K1, np.eye(2))


def test_local_kraus_matches_embedded():
    # The cheap local (tensor) application equals the embedded-matrix version.
    rng = np.random.default_rng(0)
    A = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    k2 = ch.amplitude_damping_kraus_2x2(0.4)
    fast = ch.apply_amplitude_damping(rho.copy(), k2, num_sites=3)
    slow = rho.copy()
    for K0e, K1e in ch.amplitude_damping_kraus(0.4, 3):
        slow = K0e @ slow @ K0e.conj().T + K1e @ slow @ K1e.conj().T
    assert np.allclose(fast, slow)


def test_amplitude_damping_relaxes_to_ground():
    # Repeated damping with no drive sends any state to |gg..g>.
    res = DampedReservoir(n=2, m=2, C6=1.0, tau=0.0, gamma=0.5)  # tau=0 -> U=I
    rho = np.full((res.H.dim, res.H.dim), 1.0 / res.H.dim, dtype=complex)
    for _ in range(60):
        rho = res.step(rho, u=0.0)
    assert np.isclose(rho[0, 0].real, 1.0, atol=1e-6)


def test_dephasing_mask_full_is_diagonal():
    mask = ch.dephasing_mask(2)                       # measure all sites
    assert np.array_equal(mask, np.eye(4, dtype=bool))
    partial = ch.dephasing_mask(2, measured_sites=[0])
    assert partial[0, 1]                              # |00>,|01> agree on site 0
    assert not partial[0, 2]                          # |00>,|10> differ on site 0


def test_run_shape_and_trace():
    res = DampedReservoir(n=2, m=2, C6=2.0, tau=1.0, gamma=0.1)
    X = res.run(np.random.default_rng(0).random(15), washout=3)
    assert X.shape == (12, 1 + 4 + 6)                 # bias + <n_i> + <n_i n_j>


def test_zero_damping_is_degenerate_and_damping_restores_memory():
    # gamma = 0 -> maximally-mixed degeneracy (~no memory); gamma > 0 -> memory.
    rng = np.random.default_rng(0)
    u = rng.random(1200)
    kw = dict(n=2, m=2, a=1.0, b=1.2, C6=4.0, tau=1.0, omega0=1.0,
              delta0=0.5, input_scale=2.0)
    res0 = DampedReservoir(gamma=0.0, **kw)
    resg = DampedReservoir(gamma=0.1, **kw)
    _, mc0 = memory_capacity(res0.run(u, washout=50), u, 50, max_delay=4)
    _, mcg = memory_capacity(resg.run(u, washout=50), u, 50, max_delay=4)
    assert mc0 < 0.1            # degenerate
    assert mcg > 5 * mc0        # damping restores substantial capacity
