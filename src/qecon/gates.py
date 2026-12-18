"""Quantum gates as complex matrices.

Fixed gates are module-level constants marked read-only, so they cannot be modified by
accident. Rotations follow ``R_P(theta) = exp(-i theta P / 2) = cos(theta/2) I - i sin(theta/2) P``
for a Pauli matrix ``P``; note that ``R_P(2 pi) = -I``.

Two-qubit gates are 4x4 matrices written in the basis ``|a b>`` of their two arguments, in the
order they are passed to ``apply_2q``: the first argument is the most significant bit of the
4x4 matrix (textbook convention, see D-007). For ``CNOT`` and ``CZ`` the first argument is the
control.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Gate = NDArray[np.complex128]


def _frozen(matrix: ArrayLike) -> Gate:
    array = np.array(matrix, dtype=np.complex128)
    array.setflags(write=False)
    return array


I = _frozen([[1, 0], [0, 1]])  # noqa: E741  (standard name for the identity)
X = _frozen([[0, 1], [1, 0]])
Y = _frozen([[0, -1j], [1j, 0]])
Z = _frozen([[1, 0], [0, -1]])
H = _frozen(np.array([[1, 1], [1, -1]]) / np.sqrt(2))
S = _frozen([[1, 0], [0, 1j]])
T = _frozen([[1, 0], [0, np.exp(1j * np.pi / 4)]])


def _rotation(pauli: Gate, theta: float) -> Gate:
    return np.cos(theta / 2) * I - 1j * np.sin(theta / 2) * pauli


def rx(theta: float) -> Gate:
    """Rotation by ``theta`` about the X axis of the Bloch sphere."""
    return _rotation(X, theta)


def ry(theta: float) -> Gate:
    """Rotation by ``theta`` about the Y axis of the Bloch sphere."""
    return _rotation(Y, theta)


def rz(theta: float) -> Gate:
    """Rotation by ``theta`` about the Z axis of the Bloch sphere."""
    return _rotation(Z, theta)


_P0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)  # |0><0|
_P1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)  # |1><1|


def controlled(gate: ArrayLike) -> Gate:
    """Return the 4x4 controlled version ``|0><0| ⊗ I + |1><1| ⊗ gate`` (control first)."""
    u = np.asarray(gate, dtype=np.complex128)
    if u.shape != (2, 2):
        raise ValueError(f"gate must have shape (2, 2), got {u.shape}")
    return np.kron(_P0, I) + np.kron(_P1, u)


CNOT = _frozen(controlled(X))
CX = CNOT
CZ = _frozen(controlled(Z))
SWAP = _frozen([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
