import numpy as np

from rydberg_qrc.feedback import MeasurementFeedbackReservoir
from rydberg_qrc.observables import config_occupations


def test_config_occupations():
    occ = config_occupations(2)
    # |00>, |01>, |10>, |11>  with site 0 = most significant bit.
    assert np.allclose(occ, [[0, 0], [0, 1], [1, 0], [1, 1]])


def test_transition_matrix_doubly_stochastic_without_feedback():
    res = MeasurementFeedbackReservoir(n=2, m=2, C6=2.0, tau=0.5,
                                       feedback_gain=0.0, restart="collapse")
    T = res.transition_matrix(u=0.3)
    assert np.allclose(T.sum(axis=0), 1.0)   # column stochastic
    assert np.allclose(T.sum(axis=1), 1.0)   # doubly stochastic (T = |U|^2)


def test_transition_matrix_stochastic_with_feedback():
    res = MeasurementFeedbackReservoir(n=2, m=2, C6=2.0, tau=0.5,
                                       feedback_gain=1.0, restart="collapse")
    T = res.transition_matrix(u=0.3)
    assert np.allclose(T.sum(axis=0), 1.0)            # still column stochastic
    assert not np.allclose(T.sum(axis=1), 1.0)        # feedback breaks double


def test_every_step_collapse_relaxes_to_uniform():
    # Maximally dissipative limit: doubly-stochastic mixing drives <n_i> -> 1/2,
    # i.e. single-time means lose input dependence (the degeneracy finding).
    res = MeasurementFeedbackReservoir(n=2, m=2, C6=2.0, tau=0.7,
                                       input_scale=1.0, feedback_gain=0.0,
                                       restart="collapse")
    rng = np.random.default_rng(0)
    means = res.run_ensemble(rng.random(60))
    assert np.allclose(means[-1], 0.5, atol=1e-3)


def test_trajectory_matches_ensemble_first_step():
    # Averaging many sampled trajectories reproduces the exact ensemble means.
    res = MeasurementFeedbackReservoir(n=2, m=2, C6=2.0, tau=0.6,
                                       input_scale=1.0, feedback_gain=0.5,
                                       restart="collapse")
    u = np.array([0.4, 0.7, 0.2])
    exact = res.run_ensemble(u)
    rng = np.random.default_rng(1)
    S = 4000
    avg = np.mean([res.run_trajectory(u, rng) for _ in range(S)], axis=0)
    # First step is deterministic given ground init; check all steps loosely.
    assert np.allclose(avg[0], exact[0], atol=0.03)
    assert np.allclose(avg, exact, atol=0.05)


def test_trajectory_shape_and_binary():
    res = MeasurementFeedbackReservoir(n=2, m=2, restart="ground")
    o = res.run_trajectory(np.random.default_rng(0).random(20),
                           rng=np.random.default_rng(0))
    assert o.shape == (20, 4)
    assert set(np.unique(o)).issubset({0.0, 1.0})
