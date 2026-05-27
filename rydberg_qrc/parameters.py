"""Feasible physical parameters, taken from the papers in ``cite/``.

Unit convention used throughout the simulation
----------------------------------------------
Internally the Hamiltonian is in **angular** frequency units (rad/us) and time
is in **microseconds**, so the propagator is ``exp(-i H t)`` with no extra 2*pi.
Distances are in **micrometres**. A frequency quoted in MHz (ordinary) becomes
an angular rate via :func:`mhz` (multiply by 2*pi).

Sources
-------
* Bernien et al., Nature 551, 579 (2017) -- single-atom tweezer arrays,
  |r> = |70 S_{1/2}>. Hamiltonian (their Eq. 1) is exactly the one simulated
  here. Reported V/2pi = {24, 414.3, 1536} MHz at a = {5.74, 3.57, 2.87} um,
  Omega/2pi ~ 2 MHz, blockade radius R_b ~ 9 um, sequence ~1 us.
* Dudin et al., Nature Physics 8, 790 (2012) -- mesoscopic *cloud* superatom,
  collective Rabi sqrt(N) Omega with N up to ~800 (sqrt(N) ~ 22), cloud waists
  ~6-15 um, high-n states (81S-102S), single-atom Omega up to ~5.5 MHz,
  tau = 1 us, ground-Rydberg coherence <~ 2 us (motional dephasing).
* Honer et al., PRL 107, 093601 (2011) -- superatom theory: H = (Omega_N/2)
  (|W><G| + h.c.), Omega_N = sqrt(N) Omega, N-1 dark states, and a dephasing
  Lindblad model with local jump operators (relevant to the planned
  dissipative extension).
"""

import numpy as np

TWO_PI = 2.0 * np.pi


def mhz(f_mhz):
    """Convert an ordinary frequency in MHz to an angular rate in rad/us."""
    return TWO_PI * np.asarray(f_mhz, dtype=float)


# van der Waals coefficients C6/2pi in MHz * um^6 for Rb nS_{1/2} states.
# 70S is fit from the three Bernien (2017) spacing/interaction pairs; the
# higher-n values follow the n^11 scaling and match the Dudin (2012) regime.
C6_OVER_2PI_MHZ_UM6 = {
    "70S": 8.58e5,    # Bernien 2017 (fit, consistent across 2.87-5.74 um)
    "81S": 4.4e6,     # ~ (81/70)^11 scaling
    "100S": 5.6e7,    # ~ (100/70)^11 scaling
}


def c6_angular(state="70S"):
    """Angular van der Waals coefficient (rad/us * um^6) for a given nS state."""
    return mhz(C6_OVER_2PI_MHZ_UM6[state])


def blockade_radius(c6, omega):
    """Blockade radius ``R_b = (C6 / Omega)^(1/6)`` (consistent units in/out)."""
    return (c6 / omega) ** (1.0 / 6.0)


def collective_rabi(omega, n_atoms):
    """Collective (superatom) Rabi frequency ``sqrt(N) * Omega`` (Dudin/Honer)."""
    return np.sqrt(n_atoms) * omega


# Atoms per trap in this experiment. Each cloud is a superatom in the
# single-excitation blockade limit, so the effective per-site drive is the
# collective Rabi sqrt(N) * Omega (Dudin 2012, Honer 2011). With N ~ 100-200,
# sqrt(N) ~ 10-14, so for a single-atom Omega/2pi = 2 MHz the effective
# superatom drive is Omega_N/2pi ~ 20-28 MHz.
N_ATOMS_PER_TRAP = (100, 200)


# A feasible, Bernien-like default operating point for the 2x2 grid, expressed
# in physical units (um, MHz, us). Spacings ~ R_b put the array in the strongly
# interacting (partially blockaded) regime; tau is chosen so Omega*tau ~ O(1).
DEFAULT_2x2 = dict(
    state="70S",
    a_um=8.0,
    b_um=9.0,
    omega_mhz=2.0,
    delta0_mhz=1.0,
    input_scale_mhz=3.0,   # detuning input swing, comparable to Omega
    tau_us=0.1,
)
