"""Benchmark tasks for reservoir computing.

NARMA-p (nonlinear auto-regressive moving average) is the standard test that
mixes memory and nonlinearity; see Ricci et al. (arXiv:2508.14621), Eq. (16),
and Monzani & Prati. Keep the input in [0, 0.5] for low orders to avoid the
divergence the recursion can exhibit at larger p.
"""

import numpy as np


def narma(u, order=2, coeffs=(0.3, 0.05, 1.5, 0.1)):
    """NARMA-``order`` target sequence for input ``u``.

    ``y[t+1] = a*y[t] + b*y[t]*sum(y[t-order+1 : t+1]) + g*u[t]*u[t-order+1] + d``
    with ``(a, b, g, d) = coeffs``. Returns an array the same length as ``u``.
    """
    u = np.asarray(u, dtype=float)
    a, b, g, d = coeffs
    n = len(u)
    y = np.zeros(n)
    for t in range(n - 1):
        lo = max(0, t - order + 1)
        window = y[lo:t + 1].sum()
        u_lag = u[t - order + 1] if t - order + 1 >= 0 else 0.0
        y[t + 1] = a * y[t] + b * y[t] * window + g * u[t] * u_lag + d
    return y


def narma_input(n, T=200, rng=None):
    """Quasi-periodic NARMA input (Ricci Eq. 17): product of three sines in [0, 0.2]."""
    t = np.arange(n)
    return 0.1 * (np.sin(2 * np.pi * 2.11 * t / T)
                  * np.sin(2 * np.pi * 3.73 * t / T)
                  * np.sin(2 * np.pi * 4.11 * t / T) + 1.0)
