"""State-vector evolution by tensor contraction.

A state on ``n`` qubits is reshaped into an order-``n`` tensor of shape ``(2,) * n`` and a gate
is contracted with the axes of the qubits it acts on. This costs O(2**n) per one- or two-qubit
gate, instead of the O(4**n) needed to build and apply the full ``2**n x 2**n`` operator.

With NumPy's C-order reshape, axis 0 is the most significant bit. Under the little-endian
convention (D-002) qubit ``k`` is therefore tensor axis ``n - 1 - k``.
"""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qecon.states import StateVector


def num_qubits(state: ArrayLike) -> int:
    """Return ``n`` for a state vector of length ``2**n``; raise ``ValueError`` otherwise."""
    shape = np.shape(state)
    if len(shape) != 1 or shape[0] < 2 or shape[0] & (shape[0] - 1):
        raise ValueError(f"state must be a 1-D vector of length 2**n with n >= 1, got {shape}")
    return shape[0].bit_length() - 1


def _qubit_axis(qubit: int, n: int) -> int:
    qubit = operator.index(qubit)
    if not 0 <= qubit < n:
        raise ValueError(f"qubit index {qubit} out of range for {n} qubits")
    return n - 1 - qubit


def apply_1q(state: ArrayLike, gate: ArrayLike, qubit: int) -> StateVector:
    """Apply a 2x2 ``gate`` to ``qubit`` and return the new state.

    The input is never modified. Unitarity of ``gate`` is not checked.
    """
    psi = np.asarray(state, dtype=np.complex128)
    u: NDArray[np.complex128] = np.asarray(gate, dtype=np.complex128)
    n = num_qubits(psi)
    if u.shape != (2, 2):
        raise ValueError(f"gate must have shape (2, 2), got {u.shape}")
    axis = _qubit_axis(qubit, n)

    tensor = psi.reshape((2,) * n)
    # tensordot leaves the contracted (output) axis first; move it back into place.
    result = np.tensordot(u, tensor, axes=([1], [axis]))
    return np.moveaxis(result, 0, axis).reshape(-1)


def apply_2q(state: ArrayLike, gate: ArrayLike, qubit_a: int, qubit_b: int) -> StateVector:
    """Apply a 4x4 ``gate`` to the ordered pair ``(qubit_a, qubit_b)`` and return the new state.

    ``gate`` is written in the basis ``|a b>``: ``qubit_a`` is the most significant bit of the
    4x4 matrix (D-007). For ``CNOT`` and ``CZ``, ``qubit_a`` is the control. The qubits need not
    be adjacent and may come in any order. The input is never modified.
    """
    psi = np.asarray(state, dtype=np.complex128)
    u = np.asarray(gate, dtype=np.complex128)
    n = num_qubits(psi)
    if u.shape != (4, 4):
        raise ValueError(f"gate must have shape (4, 4), got {u.shape}")
    axis_a = _qubit_axis(qubit_a, n)
    axis_b = _qubit_axis(qubit_b, n)
    if axis_a == axis_b:
        raise ValueError(f"a two-qubit gate needs two different qubits, got {qubit_a} twice")

    tensor = psi.reshape((2,) * n)
    # As a tensor, u[out_a, out_b, in_a, in_b]; contract its input indices with the two axes.
    u_tensor = u.reshape(2, 2, 2, 2)
    result = np.tensordot(u_tensor, tensor, axes=([2, 3], [axis_a, axis_b]))
    return np.moveaxis(result, [0, 1], [axis_a, axis_b]).reshape(-1)
