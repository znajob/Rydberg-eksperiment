import numpy as np

from rydberg_qrc.trajectory import TrajectoryReservoir
from rydberg_qrc.damped import DampedReservoir


def test_trajectory_shape_and_binary():
    r = TrajectoryReservoir(n=2, m=2, C6=2.0, tau=1.0, damp_prob=0.1)
    o = r.run_trajectory(np.random.default_rng(0).random(20),
                         rng=np.random.default_rng(0))
    assert o.shape == (20, 4)
    assert set(np.unique(o)).issubset({0.0, 1.0})


def test_full_damping_gives_ground():
    # damp_prob = 1 flips every excited bit to ground after each measurement.
    r = TrajectoryReservoir(n=2, m=2, C6=2.0, tau=1.0, omega0=1.0,
                            input_scale=1.0, damp_prob=1.0)
    o = r.run_trajectory(np.random.default_rng(0).random(30),
                         rng=np.random.default_rng(0))
    assert np.all(o == 0.0)


def test_trajectory_average_matches_density_matrix():
    # Classical-flip damping reproduces amplitude damping on populations, so the
    # shot-averaged <n_i> matches the exact density-matrix ensemble.
    kw = dict(n=2, m=2, a=1.0, b=1.2, C6=4.0, tau=1.0, omega0=1.0,
              delta0=0.5, input_scale=2.0)
    u = np.random.default_rng(0).random(50)
    exact = DampedReservoir(gamma=0.2, **kw).run(u)
    traj = TrajectoryReservoir(damp_prob=0.2, **kw).run_mean(
        u, n_shots=3000, rng=np.random.default_rng(1))
    assert np.max(np.abs(exact[:, :5] - traj[:, :5])) < 0.05   # bias + <n_i>


def test_meas_every_reduces_output_length():
    # meas_every=M collapses M unitaries between measurements -> n_meas = T // M.
    r = TrajectoryReservoir(n=2, m=2, C6=2.0, tau=0.5, omega0=1.0,
                            input_scale=2.0, damp_prob=0.0, meas_every=4)
    u = np.random.default_rng(0).random(20)
    o = r.run_trajectory(u, rng=np.random.default_rng(0))
    assert o.shape == (5, 4)
    feat = r.run_mean(u, n_shots=50, rng=np.random.default_rng(0))
    assert feat.shape == (5, 1 + 4 + 6)


def test_meas_every_default_matches_per_step():
    # meas_every=1 (default) must reproduce the old shape (T, num_sites).
    kw = dict(n=2, m=2, C6=2.0, tau=0.5, omega0=1.0, input_scale=1.0,
              damp_prob=0.05)
    r1 = TrajectoryReservoir(**kw)
    r2 = TrajectoryReservoir(meas_every=1, **kw)
    u = np.random.default_rng(0).random(15)
    o1 = r1.run_trajectory(u, rng=np.random.default_rng(0))
    o2 = r2.run_trajectory(u, rng=np.random.default_rng(0))
    assert o1.shape == (15, 4) and o2.shape == (15, 4)
    assert np.array_equal(o1, o2)


def test_sparse_path_runs():
    # Force the sparse Hamiltonian / Krylov state evolution on a small grid.
    r = TrajectoryReservoir(n=2, m=2, C6=2.0, tau=1.0, damp_prob=0.1, sparse=True)
    assert r.H.sparse
    o = r.run_trajectory(np.random.default_rng(0).random(10),
                         rng=np.random.default_rng(0))
    assert o.shape == (10, 4)


def test_rotate_mode_shape_and_binary():
    # Rotate mode records the raw measured occupation -> still binary, same shape.
    r = TrajectoryReservoir(n=2, m=2, C6=2.0, tau=1.0, damp_prob=0.15,
                            damp_mode="rotate")
    o = r.run_trajectory(np.random.default_rng(0).random(20),
                         rng=np.random.default_rng(0))
    assert o.shape == (20, 4)
    assert set(np.unique(o)).issubset({0.0, 1.0})


def test_rotate_zero_damping_equals_flip_zero_damping():
    # theta = 0 at damp_prob = 0: the rotation is the identity, so the
    # post-measurement state is the measured basis state -- identical to the
    # flip channel with no damping. Same seed -> identical trajectory.
    kw = dict(n=2, m=2, C6=2.0, tau=0.7, omega0=1.0, input_scale=1.5,
              damp_prob=0.0)
    u = np.random.default_rng(3).random(25)
    o_flip = TrajectoryReservoir(damp_mode="flip", **kw).run_trajectory(
        u, rng=np.random.default_rng(0))
    o_rot = TrajectoryReservoir(damp_mode="rotate", **kw).run_trajectory(
        u, rng=np.random.default_rng(0))
    assert np.array_equal(o_flip, o_rot)


def test_rotated_state_is_normalised_pure_product():
    # The post-measurement state must stay a normalised pure state.
    r = TrajectoryReservoir(n=2, m=2, C6=2.0, tau=1.0, damp_prob=0.3,
                            damp_mode="rotate")
    for bits in (np.array([0, 0, 0, 0]), np.array([1, 0, 1, 1]),
                 np.array([1, 1, 1, 1])):
        psi = r._rotated_state(bits)
        assert psi.shape == (r.dim,)
        assert np.isclose(np.vdot(psi, psi).real, 1.0)
    # An all-ground measurement maps to |0...0> exactly.
    psi0 = r._rotated_state(np.zeros(4, dtype=int))
    assert np.isclose(psi0[0], 1.0)


def test_rotate_injects_matching_ground_population():
    # gamma = sin^2(theta/2): a single qubit measured |r> has |g> population
    # equal to damp_prob after the rotation.
    r = TrajectoryReservoir(n=1, m=1, C6=0.0, tau=1.0, damp_prob=0.25,
                            damp_mode="rotate")
    psi = r._rotated_state(np.array([1]))      # the single qubit measured |r>
    p_ground = np.abs(psi[0]) ** 2
    assert np.isclose(p_ground, 0.25)


def test_rotate_extends_one_step_memory_over_flip():
    # The coherent rotation must preserve more one-step memory than the
    # classical flip at the same injected population (the Section 8 finding).
    from rydberg_qrc.train import memory_capacity
    kw = dict(n=2, m=3, a=1.0, b=1.0, C6=2.0, tau=2.0, omega0=1.0,
              input_scale=2.0, damp_prob=0.15)
    u = np.random.default_rng(7).uniform(0.0, 1.0, 400)
    mc1 = {}
    for mode in ("flip", "rotate"):
        feat = TrajectoryReservoir(damp_mode=mode, **kw).run_mean(
            u, n_shots=1500, rng=np.random.default_rng(0))
        mcs, _ = memory_capacity(feat[40:], u, washout=40, max_delay=5,
                                 lam=1e-6, train_frac=0.5)
        mc1[mode] = mcs[1]
    assert mc1["rotate"] > mc1["flip"] + 0.1
