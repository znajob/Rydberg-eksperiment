"""Regression tests for the audit fixes and the new capabilities.

Covers: windowed_target future-leakage fix, run_windowed guards + probe_last,
additive omega encoding, delta_local symmetry breaking, channels dtype /
validation fixes, AnalogQRC probe placement + position-encoding units/guard,
TrajectoryReservoir record='raw', WeakMeasurementReservoir vs its exact CPTP
reference, and the classical-null baselines.
"""

import numpy as np
import pytest

from rydberg_qrc import (
    RydbergReservoir,
    TrajectoryReservoir,
    WeakMeasurementReservoir,
    AnalogQRCReservoir,
    windowed_target,
    digitizer_features,
    lag_features,
)
from rydberg_qrc import channels as ch
from rydberg_qrc import parameters as P
from rydberg_qrc.train import ridge_fit, predict


# --------------------------- windowed protocol ---------------------------

def test_windowed_target_no_future_leakage():
    u = np.arange(10, dtype=float)
    W = 3
    # delay inside the window: unchanged behaviour.
    assert np.allclose(windowed_target(u, W, 0), u[W - 1:])
    assert np.allclose(windowed_target(u, W, W - 1), u[: len(u) - (W - 1)])
    # delay >= window: leading rows used to wrap to END-of-series values;
    # now they clamp to inputs[0].
    y = windowed_target(u, W, W)
    assert y[0] == u[0]              # was u[-1] before the fix
    assert np.allclose(y[1:], u[: len(y) - 1])
    y2 = windowed_target(u, W, W + 1)
    assert y2[0] == u[0] and y2[1] == u[0]


def test_run_windowed_raises_on_short_input():
    res = RydbergReservoir(n=1, m=2, tau=0.3)
    with pytest.raises(ValueError):
        res.run_windowed(np.zeros(3), window=5)


def test_run_windowed_probe_last_matches_tail_of_full_multiplex():
    rng = np.random.default_rng(0)
    u = rng.random(12)
    res = RydbergReservoir(n=1, m=2, C6=2.0, tau=0.4, omega0=1.0,
                           delta0=0.2, input_scale=1.0)
    W, p = 4, 2
    X_full = res.run_windowed(u, window=W, multiplex=True)
    X_last = res.run_windowed(u, window=W, multiplex=True, probe_last=p)
    nfeat = X_full.shape[1] // W
    assert X_last.shape == (len(X_full), p * nfeat)
    assert np.allclose(X_last, X_full[:, -p * nfeat:])
    with pytest.raises(ValueError):
        res.run_windowed(u, window=W, multiplex=False, probe_last=2)
    with pytest.raises(ValueError):
        res.run_windowed(u, window=W, probe_last=W + 1)


# ------------------------------ encodings --------------------------------

def test_omega_encoding_is_additive_in_angular_units():
    res = RydbergReservoir.from_physical(
        a_um=8.0, b_um=9.0, omega_mhz=2.0, input_scale_mhz=3.0,
        tau_us=0.1, encode="omega")
    omega, delta = res.drive_params(1.0)
    assert np.isclose(omega, P.mhz(2.0) + P.mhz(3.0))   # not ~2*pi overdriven
    assert np.isclose(delta, res.delta0)
    omega0, _ = res.drive_params(0.0)
    assert np.isclose(omega0, P.mhz(2.0))


def test_delta_local_breaks_site_symmetry():
    kw = dict(a_um=6.8, b_um=6.8, state="81S", omega_mhz=2.0, n_atoms=160,
              delta0_mhz=9.0, input_scale_mhz=5.0, tau_us=0.016)
    u = np.random.default_rng(1).random(6)
    res_sym = RydbergReservoir.from_physical(**kw)
    res_lad = RydbergReservoir.from_physical(**kw,
                                             delta_local_mhz=[0.0, 2.0, 4.0, 6.0])
    X_sym = res_sym.run(u)
    X_lad = res_lad.run(u)
    pops_sym = X_sym[:, 1:5]           # [bias, <n_i> x4, pairs x6]
    pops_lad = X_lad[:, 1:5]
    # Square + global drive: all four populations identical by symmetry.
    assert np.max(np.ptp(pops_sym, axis=1)) < 1e-10
    # The static detuning ladder lifts the degeneracy.
    assert np.max(np.ptp(pops_lad, axis=1)) > 1e-3


# ------------------------------- channels ---------------------------------

def test_apply_local_kraus_accepts_float_rho():
    rho = np.diag([0.25, 0.25, 0.25, 0.25])       # real float dtype
    kraus2 = ch.amplitude_damping_kraus_2x2(0.3)
    out = ch.apply_amplitude_damping(rho, kraus2, 2)
    assert np.isclose(np.trace(out).real, 1.0)
    assert out.shape == (4, 4)


def test_dephasing_mask_rejects_out_of_range_sites():
    with pytest.raises(IndexError):
        ch.dephasing_mask(3, measured_sites=[-1])
    with pytest.raises(IndexError):
        ch.dephasing_mask(3, measured_sites=[3])


# ------------------------------ analog QRC --------------------------------

def test_global_pulse_single_probe_sees_late_inputs():
    res = AnalogQRCReservoir(n=1, m=2, C6=2.0, omega=1.0, step_tau=0.5,
                             encoding="global_pulse", input_scale=1.0,
                             n_probes=1)
    x = np.array([0.1, 0.4, 0.7, 0.2, 0.9])
    x_pert = x.copy()
    x_pert[-1] += 0.3
    e0, e1 = res.embed(x), res.embed(x_pert)
    # Before the fix the single probe fired after the FIRST sub-interval,
    # making the embedding exactly independent of x[1:].
    assert not np.allclose(e0, e1)


def test_position_encoding_scale_is_dimensionless_and_guarded():
    res = AnalogQRCReservoir.from_physical(
        n=2, m=2, encoding="position", input_scale_mhz=0.5, tau_us=0.2)
    assert np.isclose(res.input_scale, 0.5)        # no 2*pi conversion
    res2 = AnalogQRCReservoir(n=2, m=2, encoding="position", input_scale=1.0)
    bad = np.zeros(res2.position_feature_dim)
    bad[0] = -2.0                                  # 1 + lambda*x = -1
    with pytest.raises(ValueError):
        res2.embed(bad)


# ------------------------- trajectory raw record ---------------------------

def test_trajectory_raw_record_dominates_post_flip():
    kw = dict(n=1, m=2, C6=2.0, tau=0.5, omega0=1.0, delta0=0.2,
              input_scale=1.0, damp_prob=0.6, damp_mode="flip")
    u = np.random.default_rng(3).random(30)
    occ_post = TrajectoryReservoir(**kw, record="post").run_trajectory(
        u, rng=np.random.default_rng(7))
    occ_raw = TrajectoryReservoir(**kw, record="raw").run_trajectory(
        u, rng=np.random.default_rng(7))
    # Same rng stream -> identical dynamics; the flip only turns 1s into 0s,
    # so the raw record dominates the post-flip record elementwise.
    assert np.all(occ_raw >= occ_post)
    assert occ_raw.sum() > occ_post.sum()          # some flips happened


# ------------------------ weak measurement engine --------------------------

def test_weak_reservoir_unraveling_matches_exact_channel():
    res = WeakMeasurementReservoir(n=1, m=2, C6=2.0, tau=0.5, omega0=1.0,
                                   delta0=0.2, input_scale=1.0, eta=0.3)
    u = np.random.default_rng(5).random(15)
    exact = res.ensemble_reference(u)
    approx = res.run_mean(u, n_shots=3000, rng=np.random.default_rng(11))
    # Click means are Bernoulli averages: sigma <~ 0.5/sqrt(3000) ~ 0.009.
    assert exact.shape == approx.shape
    assert np.max(np.abs(exact - approx)) < 0.05


def test_weak_reservoir_click_rate_scales_with_eta():
    u = np.random.default_rng(6).random(15)
    rates = []
    for eta in (0.1, 0.6):
        res = WeakMeasurementReservoir(n=1, m=2, C6=2.0, tau=0.5, omega0=1.0,
                                       delta0=0.2, input_scale=1.0, eta=eta)
        rates.append(res.ensemble_reference(u)[:, 1:3].mean())
    assert rates[1] > rates[0]


# ---------------------------- classical null -------------------------------

def test_digitizer_null_recalls_current_input():
    rng = np.random.default_rng(9)
    u = rng.random(400)
    X = digitizer_features(u, n_shots=200, rng=rng)
    ntr = 200
    w = ridge_fit(X[:ntr], u[:ntr], lam=1e-3)
    pred = predict(X[ntr:], w)
    r = np.corrcoef(pred, u[ntr:])[0, 1]
    assert r ** 2 > 0.9                            # near-perfect delay-0 recall


def test_lag_features_shift_and_pad():
    X = np.arange(12, dtype=float).reshape(6, 2)
    L = lag_features(X, lags=[2])
    assert L.shape == (6, 4)
    assert np.allclose(L[:, :2], X)
    assert np.allclose(L[2:, 2:], X[:-2])          # shifted by 2
    assert np.allclose(L[0, 2:], X[0]) and np.allclose(L[1, 2:], X[0])
    with pytest.raises(ValueError):
        lag_features(X, lags=[0])
