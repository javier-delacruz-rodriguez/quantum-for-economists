"""Computational-basis state constructors.

Qubit ordering is little-endian (see docs/DECISIONS.md, D-002): qubit 0 is the least
significant bit, so a basis state ``|q_{n-1} ... q_1 q_0>`` sits at index ``sum_k q_k 2**k``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

StateVector = NDArray[np.complex128]


def zero_state(n: int) -> StateVector:
    """Return ``|0...0>`` on ``n`` qubits as a vector of length ``2**n``."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"number of qubits must be a positive integer, got {n!r}")
    state = np.zeros(2**n, dtype=np.complex128)
    state[0] = 1.0
    return state


def basis_state(label: str) -> StateVector:
    """Return the computational basis state given by a ket label.

    The label is read like a ket: the leftmost character is qubit ``n-1`` and the
    rightmost is qubit 0, so ``"011"`` means q0 = 1, q1 = 1, q2 = 0 (index 3).
    This matches ``qiskit.quantum_info.Statevector.from_label`` for ``0``/``1`` labels.
    """
    if not isinstance(label, str) or not label or set(label) - {"0", "1"}:
        raise ValueError(f"label must be a non-empty string of '0' and '1', got {label!r}")
    state = np.zeros(2 ** len(label), dtype=np.complex128)
    state[int(label, 2)] = 1.0
    return state
