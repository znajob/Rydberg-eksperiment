import numpy as np
import pytest

from rydberg_qrc import AnalogQRCReservoir, sliding_windows
from rydberg_qrc.hamiltonian import RydbergHamiltonian
from rydberg_qrc.evolution import propagate_constant


def test_hamiltonian_local_detuning():
    # delta_local of all zeros must match the original uniform-detuning matrix;
    # a uniform delta_local = c must equal shifting the global delta by c.
    H = RydbergHamiltonian(2, 2, 1.0, 1.0, 1.0)
    M = H.matrix(omega=1.3, delta=0.5)
    assert np.allclose(M, H.matrix(omega=1.3, delta=0.5, delta_local=[0, 0, 0, 0]))
    assert np.allclose(M, H.matrix(omega=1.3, delta=0.5 - 0.2,
                                   delta_local=[0.2, 0.2, 0.2, 0.2]))


def test_features_per_probe_and_embedding_shape():
    res = AnalogQRCReservoir(n=2, m=2, encoding="local_pulse", n_probes=3,
                              omega=1.0, input_scale=1.0, step_tau=0.5)
    # 4 sites: 4 <Z_j> + 6 <Z_j Z_k> = 10 features per probe.
    assert res.features_per_probe == 10
    emb = res.embed([0.1, 0.2, 0.3, 0.4])
    assert emb.shape == (3 * 10,)


def test_local_pulse_is_deterministic_and_input_dependent():
    res = AnalogQRCReservoir(n=2, m=2, encoding="local_pulse", n_probes=2,
                              omega=1.0, input_scale=2.0, step_tau=0.5)
    e1 = res.embed([0.1, 0.2, 0.3, 0.4])
    e2 = res.embed([0.1, 0.2, 0.3, 0.4])
    e3 = res.embed([0.5, 0.5, 0.5, 0.5])
    assert np.allclose(e1, e2)
    assert not np.allclose(e1, e3)


def test_local_pulse_zero_input_matches_baseline_evolution():
    # With zero input the local-pulse Hamiltonian collapses to the baseline.
    res = AnalogQRCReservoir(n=2, m=2, encoding="local_pulse",
                              omega=1.0, delta0=0.5, input_scale=2.0,
                              step_tau=0.5, n_probes=2)
    got = res.embed([0.0, 0.0, 0.0, 0.0])
    H = res.H.matrix(omega=1.0, delta=0.5)
    psi = res._ground()
    feats = []
    for _ in range(2):
        psi = propagate_constant(psi, H, res.step_tau)
        feats.append(res._probe(psi))
    expected = np.concatenate(feats)
    assert np.allclose(got, expected)


def test_global_pulse_shape_and_input_dependence():
    res = AnalogQRCReservoir(n=2, m=2, encoding="global_pulse",
                              omega=1.0, input_scale=1.0, step_tau=0.4,
                              n_probes=None)
    x = [0.1, 0.5, 0.3, 0.8]
    e = res.embed(x)
    # n_probes=None probes every sub-interval: 4 probes * 10 features = 40.
    assert e.shape == (4 * 10,)
    assert not np.allclose(e, res.embed([0.8, 0.3, 0.5, 0.1]))    # order matters


def test_position_encoding_feature_dim_and_shape():
    # 2x2: n*(m-1) = 2*1 = 2 row NN bonds -> 2 features.
    res = AnalogQRCReservoir(n=2, m=2, encoding="position",
                              omega=1.0, input_scale=0.5, step_tau=0.5, n_probes=2)
    assert res.position_feature_dim == 2
    e = res.embed([0.1, -0.2])
    assert e.shape == (2 * 10,)
    # Zero input -> unmodulated H_int -> should match baseline evolution.
    e0 = res.embed([0.0, 0.0])
    H = res.H.matrix(omega=1.0, delta=0.0)
    psi = res._ground()
    feats = []
    for _ in range(2):
        psi = propagate_constant(psi, H, res.step_tau)
        feats.append(res._probe(psi))
    assert np.allclose(e0, np.concatenate(feats))


def test_encoding_wrong_length_raises():
    res = AnalogQRCReservoir(n=2, m=2, encoding="local_pulse")
    with pytest.raises(ValueError):
        res.embed([0.1, 0.2, 0.3])     # 3 != 4 sites
    res2 = AnalogQRCReservoir(n=2, m=2, encoding="position")
    with pytest.raises(ValueError):
        res2.embed([0.1, 0.2, 0.3])    # 3 != 2 bonds


def test_sliding_windows():
    s = np.arange(10)
    W = sliding_windows(s, window=3)
    assert W.shape == (7, 3)
    assert np.array_equal(W[0], [0, 1, 2])
    assert np.array_equal(W[-1], [6, 7, 8])
    with pytest.raises(ValueError):
        sliding_windows([0.0, 1.0], window=3)


def test_embed_batch_round_trip():
    res = AnalogQRCReservoir(n=2, m=2, encoding="local_pulse", n_probes=2)
    X = np.array([[0.1, 0.2, 0.3, 0.4], [0.0, 0.5, 0.5, 1.0]])
    PHI = res.embed_batch(X)
    assert PHI.shape == (2, 2 * 10)
    for i in range(2):
        assert np.allclose(PHI[i], res.embed(X[i]))


def _kw(**extra):
    base = dict(n=2, m=2, a=1.0, b=1.0, C6=2.0, omega=1.0, encoding="global_pulse",
                input_scale=2.0, step_tau=0.5, n_probes=4)
    base.update(extra)
    return base


def test_shot_noise_default_is_exact():
    # Without ``n_shots`` the embedding stays the exact expectation value.
    r0 = AnalogQRCReservoir(**_kw())
    r1 = AnalogQRCReservoir(**_kw(n_shots=None, seed=0))
    x = [0.1, 0.5, 0.3, 0.8]
    assert np.allclose(r0.embed(x), r1.embed(x))


def test_shot_noise_converges_to_exact():
    # Large n_shots -> embedding matches exact within statistical error 1/sqrt(N).
    x = [0.1, 0.5, 0.3, 0.8]
    e_exact = AnalogQRCReservoir(**_kw()).embed(x)
    e_shots = AnalogQRCReservoir(**_kw(n_shots=20000, seed=0)).embed(x)
    # Per-feature std ~ 1/sqrt(20000) ~ 7e-3; allow several sigma.
    assert np.max(np.abs(e_exact - e_shots)) < 0.05


def test_shot_noise_reproducible_with_seed():
    x = [0.2, 0.7, 0.1, 0.9]
    a = AnalogQRCReservoir(**_kw(n_shots=200, seed=42)).embed(x)
    b = AnalogQRCReservoir(**_kw(n_shots=200, seed=42)).embed(x)
    assert np.allclose(a, b)


def test_shot_noise_scaling_1_over_sqrt_N():
    # Std of the sample-mean estimator scales as 1/sqrt(n_shots).
    x = [0.3, 0.5, 0.7, 0.2]
    sigmas = []
    for N_s in (100, 1000):
        r = AnalogQRCReservoir(**_kw(n_shots=N_s, seed=0))
        samples = np.array([r.embed(x) for _ in range(40)])
        sigmas.append(samples.std(axis=0).mean())
    # sigma(100)/sigma(1000) should be ~sqrt(10) ~ 3.16 -- generous bracket.
    ratio = sigmas[0] / sigmas[1]
    assert 2.0 < ratio < 5.0


def test_shot_noise_outputs_in_valid_range():
    # Each sampled <Z_j> is the mean of n_shots Bernoulli +/- 1 outcomes, so
    # the embedding is always in [-1, 1] regardless of the (small) n_shots.
    r = AnalogQRCReservoir(**_kw(n_shots=30, seed=0))
    e = r.embed([0.1, 0.5, 0.3, 0.8])
    assert e.min() >= -1.0 - 1e-12 and e.max() <= 1.0 + 1e-12
