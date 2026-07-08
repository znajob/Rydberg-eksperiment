"""Feasible physical parameters, taken from the papers in ``cite/``.

Unit convention used throughout the simulation
----------------------------------------------
Internally the Hamiltonian is in **angular** frequency units (rad/us) and time
is in **microseconds**, so the propagator is ``exp(-i H t)`` with no extra 2*pi.
Distances are in **micrometres**. A frequency quoted in MHz (ordinary) becomes
an angular rate via :func:`mhz` (multiply by 2*pi).

Species
-------
The experiment uses **cesium (133-Cs)** clouds. The van der Waals coefficients
below are therefore for **Cs** nS_{1/2} states, computed with the Alkali Rydberg
Calculator (ARC, perturbative C6). **Sign convention:** ARC's
``getC6perturbatively`` defines the pair shift as ``V = -C6_ARC / R^6`` and
returns *negative* values for the alkali nS states tabulated here, i.e. the
physical interaction is **repulsive** (blockade). Cross-check: ARC gives
-862.7 GHz*um^6 for Rb 70S, whose interaction is known repulsive and was fit
as +858 GHz*um^6 by Bernien 2017 (0.6% agreement in magnitude). The Cs nS
states below are repulsive in exactly the same way, so the code's
``H = ... + C6/r^6 * n_i n_j`` with the positive magnitudes stored here is
physically correct as-is — no detuning sign flip is needed for the real
experiment. (An earlier version of this docstring wrongly called Cs nS
"attractive" by misreading ARC's sign convention.)

Sources
-------
* Dudin et al., Nature Physics 8, 790 (2012) -- **rubidium-87** mesoscopic
  *cloud* superatom (81S-102S), the closest demonstrated platform to the Cs
  cloud experiment modelled here: collective Rabi sqrt(N) Omega with N up to
  ~800 (sqrt(N) ~ 22), cloud waists ~6-15 um, single-atom Omega up to
  ~5.5 MHz, tau = 1 us, ground-Rydberg coherence <~ 2 us (motional
  dephasing), readout by retrieval of the excitation as a photon.
* Bernien et al., Nature 551, 579 (2017) -- **rubidium** single-atom tweezer
  arrays, |r> = |70 S_{1/2}>. Used here only for the Hamiltonian form (their
  Eq. 1 is exactly the one simulated) and as a spacing/Omega reference, NOT for
  the C6 magnitude (that paper is Rb, not Cs).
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


# |C6|/2pi in MHz * um^6 for CESIUM nS_{1/2} states, from ARC (arc.Caesium,
# getC6perturbatively). The interaction is REPULSIVE; ARC returns negative
# numbers only because its convention is V = -C6_ARC/R^6 -- see module
# docstring. Values scale as (n*)^11 with the Cs S-state quantum defect ~4.05.
# For comparison, Rb 70S is |C6|/2pi = 8.6e5 MHz*um^6 (~33% larger than Cs 70S).
C6_OVER_2PI_MHZ_UM6 = {
    "60S": 1.016e5,
    "70S": 6.466e5,
    "80S": 3.182e6,
    "81S": 3.688e6,   # Dudin (2012) cesium regime
    "90S": 1.282e7,
    "100S": 4.418e7,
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
# superatom drive is Omega_eff/2pi ~ 20-28 MHz.
N_ATOMS_PER_TRAP = (100, 200)


# A feasible cesium operating point for the 2x2 grid, matching the "suggested
# operating point" of note/qrc_rydberg_note.tex. Cs |81S_{1/2}> with a cloud of
# ~160 atoms gives a collective drive Omega_eff/2pi = sqrt(160)*2 ~ 25 MHz and a
# blockade radius R_b ~ 7 um; a square with side a = b ~ 6.8 um ~ R_b then sets
# the nearest-edge interaction to V/Omega_eff ~ 1.5 (diagonal ~ 0.2). Pass this
# straight to ``from_physical(**DEFAULT_2x2)`` (``n_atoms`` is accepted by every
# reservoir class). The fading-memory knob is set separately per class -- reset
# angle theta ~ 0.4, i.e. ``damp_prob = sin^2(theta/2) ~ 0.04`` (Trajectory
# reservoir) or the equivalent ``gamma`` (DampedReservoir) -- and is scanned in
# calibration, so it is intentionally not baked in here.
#
# SELF-CONSISTENCY CAVEAT (superatom model validity). The two-level-superatom
# picture with a point-dipole V = C6/r^6 between sites requires the cloud
# radius to be small compared with BOTH the blockade radius R_b (~7 um; single
# excitation per cloud) and the trap spacing a (=6.8 um; otherwise the
# inter-cloud r^-6 average is strongly inhomogeneously broadened and the
# point-dipole V is not a single number). Dudin-2012-style cloud waists of
# 6-15 um violate this at a = 6.8 um: the model as parameterized needs clouds
# of ~1 um scale, or a larger spacing with a higher-n state (R_b and the
# allowed spacing grow with n). Treat DEFAULT_2x2 as the *dimensionless-ratio*
# target (V_edge/Omega_eff ~ 1.5, Omega_eff*tau ~ 2.5), not a literal claim
# that 6-15 um clouds behave as point superatoms at 6.8 um spacing.
DEFAULT_2x2 = dict(
    state="81S",
    a_um=6.8,
    b_um=6.8,
    omega_mhz=2.0,          # single-atom Rabi; sqrt(N) enhancement via n_atoms
    n_atoms=160,            # collective drive Omega_eff = sqrt(160)*Omega ~ 25 MHz
    delta0_mhz=9.0,         # ~0.35 * Omega_eff
    input_scale_mhz=5.0,    # ~0.20 * Omega_eff (detuning input swing)
    tau_us=0.016,           # Omega_eff * tau ~ 2.5 (quench angle)
)
