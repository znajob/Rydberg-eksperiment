"""Classical null baselines for honest QRC benchmarking.

**Why this module is mandatory.** An adversarial re-analysis of this project's
scheme benchmarks showed that once free classical post-processing (lag
registers, feature products) is allowed and the input is classically known,
a trivial *sample-and-hold Bernoulli digitizer* -- no quantum reservoir at all,
just noisy direct measurements of the current input fed through the identical
lag/ridge pipeline -- saturated the delayed-recall memory-capacity task
(MC ~ 6.0 of a 6.03 ceiling at every shot budget, vs 4.6 for the best quantum
scheme) and solved NARMA-2 (test NMSE 0.065 at 800 runs) where every quantum
scheme was stuck at NMSE >= 1. Two lessons:

1. Delayed-recall MC evaluated on features that include a classical delay line
   ranks *encoder signal-to-noise into that delay line*, not reservoir memory.
   A genuine reservoir-memory claim needs features drawn from the current
   measurement event only (no lags), or a task the null provably cannot do.
2. Whatever classical post-processing (lags, quadratic features) the quantum
   pipeline is given must be given to this null as well, at the same shot
   budget. Report the null's score next to every reservoir score.

Cost accounting: one digitizer "shot" corresponds to one prepared-and-measured
experimental sequence, the same unit as one reservoir trajectory.
"""

import numpy as np


def digitizer_features(inputs, n_shots, n_channels=1, rng=None,
                       include_correlations=True):
    """Sample-and-hold Bernoulli digitizer: the no-reservoir null encoder.

    For each input ``u_k`` (clipped to [0, 1]) and each of ``n_channels``
    independent channels, draw ``n_shots`` Bernoulli(u_k) bits and average
    them -- a direct, shot-noisy classical measurement of the current input
    with the same binary-outcome statistics as an occupation readout. Returns
    the ``(len(inputs), n_features)`` design matrix with the same layout as
    the reservoir engines: bias, per-channel means, and (optionally) the
    upper-triangle pair products from the same bits.

    Rescale inputs to [0, 1] before calling; values outside are clipped.
    """
    rng = np.random.default_rng() if rng is None else rng
    u = np.clip(np.asarray(inputs, dtype=float), 0.0, 1.0)
    T = len(u)
    bits = (rng.random((T, n_shots, n_channels)) < u[:, None, None]).astype(float)
    mean = bits.mean(axis=1)
    parts = [np.ones((T, 1)), mean]
    if include_correlations and n_channels > 1:
        pair = np.einsum("tsi,tsj->tij", bits, bits) / n_shots
        iu = np.triu_indices(n_channels, 1)
        parts.append(pair[:, iu[0], iu[1]])
    return np.concatenate(parts, axis=1)


def lag_features(X, lags):
    """Append lagged copies of feature rows (a classical delay line).

    For each lag ``l`` in ``lags`` the rows of ``X`` shifted down by ``l`` are
    appended as extra columns; the first ``l`` rows are padded with row 0
    (edge padding -- a small, washout-covered bias instead of future leakage).
    This is free classical post-processing: if a reservoir benchmark uses it,
    the classical null must get it too, and any resulting "memory" out to
    ``max(lags)`` (x ``meas_every``) steps is supplied by the register, not by
    the reservoir.
    """
    X = np.asarray(X, dtype=float)
    parts = [X]
    for l in lags:
        if l < 1:
            raise ValueError("lags must be positive integers")
        shifted = np.vstack([np.repeat(X[:1], l, axis=0), X[:-l]])
        parts.append(shifted)
    return np.concatenate(parts, axis=1)
