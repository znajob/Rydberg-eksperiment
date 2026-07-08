"""Benchmark tasks for reservoir computing.

NARMA-p (nonlinear auto-regressive moving average) is the standard test that
mixes memory and nonlinearity. The recursion implemented below is the standard
Atiya-Parlos-style form used across the reservoir-computing literature; it is
*not* identical to the variants printed in Ricci et al. (arXiv:2508.14621) or
Monzani & Prati (their equations differ in the input-product term, and targets
generated from the different forms disagree substantially), so comparisons
with those papers must regenerate targets with their exact recursion. Keep the
input in [0, 0.5] for low orders to avoid the divergence the recursion can
exhibit at larger p.

Input scaling matters for the reservoir, not only for the recursion: the
input swing must be commensurate with the drive it modulates. A [0, 0.2]
input on a detuning scale of 5 MHz against a 25 MHz collective Rabi drives
the features ~5x more weakly than a [0, 1] input — weak enough that NARMA-2
becomes unresolvable at realistic shot budgets even though the infinite-shot
NMSE looks fine. Scale the drive (``input_scale``) to the input range in use.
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
    """Quasi-periodic NARMA input: product of three sines, mapped into [0, 0.2].

    Modeled on the quasi-periodic drive of Ricci et al. (arXiv:2508.14621) but
    not a verbatim copy of their Eq. (17). Two caveats for benchmarking: the
    signal is deterministic and nonstationary across a train/test time split
    (test NMSE can exceed 1 even for a sensible readout), and its small [0, 0.2]
    swing under-drives the reservoir unless ``input_scale`` is raised
    accordingly (see module docstring).
    """
    t = np.arange(n)
    return 0.1 * (np.sin(2 * np.pi * 2.11 * t / T)
                  * np.sin(2 * np.pi * 3.73 * t / T)
                  * np.sin(2 * np.pi * 4.11 * t / T) + 1.0)
