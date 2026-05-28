"""Quantum reservoir computing with a driven Rydberg-atom grid.

Closed-system (unitary) simulation of the driven Rydberg Ising model on an
``n x m`` grid. Lindblad dissipation and large-grid scaling are planned
extensions.
"""

from .hamiltonian import RydbergHamiltonian
from .reservoir import RydbergReservoir, windowed_target
from .feedback import MeasurementFeedbackReservoir
from .damped import DampedReservoir
from .trajectory import TrajectoryReservoir
from .analog_qrc import AnalogQRCReservoir, sliding_windows
from .geometry import grid_positions, distance_matrix, interaction_matrix
from .diagnostics import level_spacing_ratio
from .tasks import narma, narma_input
from . import parameters
from .evolution import propagate_constant, propagate, propagator
from .observables import (
    rydberg_populations,
    density_density,
    connected_correlations,
    feature_vector,
)
from .operators import ground_state

__all__ = [
    "RydbergHamiltonian",
    "RydbergReservoir",
    "windowed_target",
    "MeasurementFeedbackReservoir",
    "DampedReservoir",
    "TrajectoryReservoir",
    "AnalogQRCReservoir",
    "sliding_windows",
    "level_spacing_ratio",
    "narma",
    "narma_input",
    "parameters",
    "grid_positions",
    "distance_matrix",
    "interaction_matrix",
    "propagate_constant",
    "propagate",
    "propagator",
    "rydberg_populations",
    "density_density",
    "connected_correlations",
    "feature_vector",
    "ground_state",
]

__version__ = "0.1.0"
