import numpy as np

from rydberg_qrc.reservoir import RydbergReservoir, windowed_target
from rydberg_qrc.train import ridge_fit, predict, nrmse


def test_feature_matrix_shape():
    res = RydbergReservoir(n=2, m=2, tau=1.0, include_correlations=True)
    inputs = np.random.default_rng(0).random(20)
    X = res.run(inputs, washout=5)
    # bias(1) + populations(4) + upper-tri correlations(6) = 11 features.
    assert X.shape == (15, 11)


def test_features_without_correlations():
    res = RydbergReservoir(n=2, m=2, include_correlations=False)
    X = res.run(np.zeros(3))
    assert X.shape == (3, 1 + 4)  # bias + 4 populations


def test_deterministic_and_input_dependent():
    res = RydbergReservoir(n=2, m=2, C6=2.0, tau=1.0, input_scale=2.0)
    u = np.array([0.1, 0.5, 0.9, 0.2])
    X1 = res.run(u)
    X2 = res.run(u)
    assert np.allclose(X1, X2)  # deterministic
    X3 = res.run(u[::-1])
    assert not np.allclose(X1, X3)  # depends on input order (has memory)


def test_windowed_target_alignment():
    u = np.arange(10.0)
    W = 4
    # delay 0 = most recent input fed (inputs[W-1:]); delay W-1 = earliest.
    assert np.allclose(windowed_target(u, W, 0), u[W - 1:])
    assert np.allclose(windowed_target(u, W, W - 1), u[: len(u) - (W - 1)])


def test_windowed_short_term_memory():
    # Closed dynamics has no fading memory, so we use the restart protocol:
    # inputs inside the window are linearly recoverable, those outside are not.
    rng = np.random.default_rng(1)
    res = RydbergReservoir.from_physical(
        a_um=8.0, b_um=9.0, omega_mhz=2.0, delta0_mhz=1.0,
        input_scale_mhz=3.0, tau_us=0.1, n_atoms=150,
    )
    u = rng.random(900)
    W = 5
    X = res.run_windowed(u, window=W, multiplex=True)
    ntr = len(X) // 2

    def recall(delay):
        y = windowed_target(u, W, delay)
        w = ridge_fit(X[:ntr], y[:ntr], lam=1e-8)
        return nrmse(y[ntr:], predict(X[ntr:], w))

    assert recall(W - 1) < 0.2     # earliest in-window input: near-perfect
    assert recall(0) < 0.3         # most recent input: still recoverable
    assert recall(W) > 0.8         # outside the window: no information


def test_from_physical_collective_rabi():
    base = RydbergReservoir.from_physical(omega_mhz=2.0, n_atoms=None)
    sup = RydbergReservoir.from_physical(omega_mhz=2.0, n_atoms=100)
    # Superatom drive is enhanced by sqrt(N).
    assert np.isclose(sup.omega0 / base.omega0, np.sqrt(100))
