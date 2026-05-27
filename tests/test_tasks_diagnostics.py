import numpy as np

from rydberg_qrc.tasks import narma, narma_input
from rydberg_qrc.diagnostics import (level_spacing_ratio,
                                     level_spacing_ratio_interior,
                                     level_spacing_ratio_chebyshev, POISSON, GOE)
from rydberg_qrc.hamiltonian import RydbergHamiltonian
from rydberg_qrc.train import task_nmse, ridge_fit, predict
from rydberg_qrc.damped import DampedReservoir


def test_narma_shape_deterministic_bounded():
    rng = np.random.default_rng(0)
    u = 0.5 * rng.random(500)
    y = narma(u, order=2)
    assert y.shape == u.shape
    assert np.allclose(y, narma(u, order=2))      # deterministic
    assert np.all(np.isfinite(y)) and np.max(np.abs(y)) < 1e3


def test_narma_input_range():
    x = narma_input(200)
    assert x.shape == (200,)
    assert x.min() >= 0.0 and x.max() <= 0.21


def test_level_spacing_poisson_vs_goe():
    rng = np.random.default_rng(0)
    # Random diagonal (uncorrelated levels) -> Poisson.
    diag = np.diag(np.sort(rng.random(2000)))
    assert abs(level_spacing_ratio(diag) - POISSON) < 0.05
    # GOE: symmetrized Gaussian matrix -> Wigner-Dyson.
    A = rng.standard_normal((600, 600))
    goe = (A + A.T) / 2
    assert abs(level_spacing_ratio(goe) - GOE) < 0.03


def test_level_spacing_sparse_and_interior():
    # Sparse densify-real path equals dense; interior block is close to full.
    Hd = RydbergHamiltonian(3, 3, 1.0, 1.0, 2.0, sparse=False)
    Hs = RydbergHamiltonian(3, 3, 1.0, 1.0, 2.0, sparse=True)
    eps = 0.5 * (2 * np.random.default_rng(0).random(9) - 1)
    Md = Hd.matrix(1.0, 0.5) + sum(e * Hd.n_op[i] for i, e in enumerate(eps))
    Ms = Hs.matrix(1.0, 0.5) + sum(e * Hs.n_op[i] for i, e in enumerate(eps))
    r_dense = level_spacing_ratio(Md)
    assert np.isclose(level_spacing_ratio(Ms), r_dense, atol=1e-6)   # sparse == dense
    assert abs(level_spacing_ratio_interior(Ms, k=200) - r_dense) < 0.06
    # Chebyshev-filtered interior (matvec-only) also recovers the bulk ratio.
    assert abs(level_spacing_ratio_chebyshev(Ms, n_levels=120, seed=0) - r_dense) < 0.07


def test_task_nmse_runs_on_narma():
    rng = np.random.default_rng(1)
    u = 0.5 * rng.random(800)
    y = narma(u, order=2)
    res = DampedReservoir(n=2, m=2, a=1.0, b=1.2, C6=4.0, tau=1.0,
                          omega0=1.0, delta0=0.5, input_scale=2.0, gamma=0.1)
    X = res.run(u, washout=50)
    nmse = task_nmse(X, y, washout=50)
    assert np.isfinite(nmse) and nmse >= 0.0
