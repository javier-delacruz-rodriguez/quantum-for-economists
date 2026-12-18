"""Bell and GHZ states, and bipartite entanglement of pure states.

For a pure state on qubits split into a subsystem ``A`` and its complement ``B``, write the
amplitudes as a ``2**|A| x 2**|B|`` matrix ``M``. Its singular values are the Schmidt
coefficients: the state is a product state iff ``rank(M) = 1``, and the entanglement entropy
is the Shannon entropy of the squared singular values. The reduced density matrix of ``A`` is
``rho_A = M M^†``.

Rows of ``M`` (and of ``rho_A``) are indexed little-endian over ``subsystem``, as in
``qecon.measurement``: ``subsystem[0]`` is the least significant bit.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qecon.circuit import Circuit
from qecon.measurement import NORM_TOL, _check_qubits
from qecon.simulator import num_qubits

BELL_STATES = ("phi+", "phi-", "psi+", "psi-")
_ZERO_TOL = 1e-15


# --- Standard entangled states -----------------------------------------------------------------


def bell_circuit(kind: str = "phi+") -> Circuit:
    """Circuit preparing a Bell state from ``|00>`` (qubit 0 is the control).

    ``phi± = (|00> ± |11>)/√2`` and ``psi± = (|01> ± |10>)/√2``, exactly (no global phase).
    """
    circuit = Circuit(2)
    if kind == "phi+":
        pass
    elif kind == "phi-":
        circuit.x(0)
    elif kind in ("psi+", "psi-"):
        circuit.x(1)
    else:
        raise ValueError(f"kind must be one of {BELL_STATES}, got {kind!r}")
    circuit.h(0).cx(0, 1)
    if kind == "psi-":
        circuit.z(1)  # (|10> + |01>)/√2  ->  (|01> - |10>)/√2
    return circuit


def ghz_circuit(n: int) -> Circuit:
    """Circuit preparing ``(|0...0> + |1...1>)/√2`` on ``n >= 2`` qubits (H, then a CNOT chain)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"a GHZ state needs an integer n >= 2, got {n!r}")
    circuit = Circuit(n).h(0)
    for k in range(n - 1):
        circuit.cx(k, k + 1)
    return circuit


# --- Bipartite entanglement --------------------------------------------------------------------


def bipartition_matrix(state: ArrayLike, subsystem: Iterable[int]) -> NDArray[np.complex128]:
    """Reshape a state into the ``2**|A| x 2**|B|`` amplitude matrix for ``A = subsystem``."""
    psi = np.asarray(state, dtype=np.complex128)
    n = num_qubits(psi)
    qs = _check_qubits(subsystem, n)
    rest = [q for q in range(n) if q not in qs]
    # Axis n-1-q holds qubit q; list each side most significant bit first.
    axes = [n - 1 - q for q in reversed(qs)] + [n - 1 - q for q in reversed(rest)]
    return np.transpose(psi.reshape((2,) * n), axes).reshape(2 ** len(qs), -1)


def schmidt_coefficients(state: ArrayLike, subsystem: Iterable[int]) -> NDArray[np.float64]:
    """Schmidt coefficients across ``subsystem | rest``, in decreasing order."""
    matrix = bipartition_matrix(state, subsystem)
    norm = np.linalg.norm(matrix)
    if abs(norm - 1.0) > NORM_TOL:
        raise ValueError(f"state is not normalised (norm = {norm:.12g})")
    return np.linalg.svd(matrix, compute_uv=False)


def schmidt_rank(state: ArrayLike, subsystem: Iterable[int], tol: float = 1e-10) -> int:
    """Number of Schmidt coefficients above ``tol``; 1 iff the bipartition is a product."""
    return int(np.sum(schmidt_coefficients(state, subsystem) > tol))


def entanglement_entropy(state: ArrayLike, subsystem: Iterable[int], base: float = 2) -> float:
    """Von Neumann entropy of the reduced state of ``subsystem`` (in bits by default).

    ``S = -sum_i lambda_i log(lambda_i)`` with ``lambda_i`` the squared Schmidt coefficients.
    It is 0 for product states and at most ``min(|A|, |B|)`` bits.
    """
    weights = schmidt_coefficients(state, subsystem) ** 2
    weights = weights[weights > _ZERO_TOL]
    entropy = -np.sum(weights * np.log(weights)) / np.log(base)
    return max(0.0, float(entropy))


def reduced_density_matrix(state: ArrayLike, subsystem: Iterable[int]) -> NDArray[np.complex128]:
    """Reduced density matrix ``rho_A = Tr_B |psi><psi|``, little-endian over ``subsystem``."""
    matrix = bipartition_matrix(state, subsystem)
    return matrix @ matrix.conj().T
