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


def test_sparse_path_runs():
    # Force the sparse Hamiltonian / Krylov state evolution on a small grid.
    r = TrajectoryReservoir(n=2, m=2, C6=2.0, tau=1.0, damp_prob=0.1, sparse=True)
    assert r.H.sparse
    o = r.run_trajectory(np.random.default_rng(0).random(10),
                         rng=np.random.default_rng(0))
    assert o.shape == (10, 4)
