"""Quantum computing for economists: a NumPy state-vector simulator."""

__version__ = "0.1.0"

from qecon.circuit import Circuit, Operation  # noqa: E402
from qecon.entanglement import (  # noqa: E402
    bell_circuit,
    entanglement_entropy,
    ghz_circuit,
    reduced_density_matrix,
    schmidt_coefficients,
)
from qecon.measurement import (  # noqa: E402
    collapse,
    counts,
    expectation,
    expectation_diagonal,
    measure_qubit,
    probabilities,
    sample,
)
from qecon.states import basis_state, zero_state  # noqa: E402

__all__ = [
    "Circuit",
    "Operation",
    "__version__",
    "basis_state",
    "bell_circuit",
    "collapse",
    "counts",
    "entanglement_entropy",
    "expectation",
    "expectation_diagonal",
    "ghz_circuit",
    "measure_qubit",
    "probabilities",
    "reduced_density_matrix",
    "sample",
    "schmidt_coefficients",
    "zero_state",
]
