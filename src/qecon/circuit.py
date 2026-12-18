"""A minimal quantum circuit: an ordered list of gates applied to a state vector.

``Circuit`` is a mutable builder with a fluent interface::

    bell = Circuit(2).h(0).cx(0, 1)
    state = bell.run()

Each gate is stored as an immutable ``Operation`` holding its matrix, so running a circuit is
just a sequence of ``apply_1q`` / ``apply_2q`` calls. Gate names follow Qiskit's (``h``,
``cx``, ``rz`` ...), which keeps the later cross-check against Qiskit straightforward.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qecon import gates
from qecon.simulator import apply_1q, apply_2q, num_qubits
from qecon.states import StateVector, basis_state, zero_state


@dataclass(frozen=True, eq=False)
class Operation:
    """One gate in a circuit: its name, the qubits it acts on, its matrix and parameters.

    For two-qubit operations the matrix is read in the basis ``|a b>`` of
    ``qubits = (a, b)`` (D-007).
    """

    name: str
    qubits: tuple[int, ...]
    matrix: NDArray[np.complex128]
    params: tuple[float, ...] = ()

    def inverse(self) -> Operation:
        """Return the adjoint operation (conjugate transpose of the matrix)."""
        matrix = _read_only(self.matrix.conj().T)
        if self.name in _SELF_INVERSE:
            return Operation(self.name, self.qubits, matrix)
        if self.name in _ROTATIONS:
            return Operation(self.name, self.qubits, matrix, tuple(-p for p in self.params))
        if self.name in _ADJOINT_NAMES:
            return Operation(_ADJOINT_NAMES[self.name], self.qubits, matrix)
        name = self.name.removesuffix("_dg") if self.name.endswith("_dg") else f"{self.name}_dg"
        return Operation(name, self.qubits, matrix, self.params)


_SELF_INVERSE = frozenset({"id", "x", "y", "z", "h", "cx", "cz", "swap"})
_ROTATIONS = frozenset({"rx", "ry", "rz"})
_ADJOINT_NAMES = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t"}


def _read_only(matrix: ArrayLike) -> NDArray[np.complex128]:
    array = np.array(matrix, dtype=np.complex128)  # always a copy
    array.setflags(write=False)
    return array


class Circuit:
    """An ordered sequence of one- and two-qubit gates on ``num_qubits`` qubits."""

    def __init__(self, num_qubits: int) -> None:
        if isinstance(num_qubits, bool) or not isinstance(num_qubits, int) or num_qubits < 1:
            raise ValueError(f"number of qubits must be a positive integer, got {num_qubits!r}")
        self._num_qubits = num_qubits
        self._operations: list[Operation] = []

    # --- Introspection ----------------------------------------------------------------------

    @property
    def num_qubits(self) -> int:
        return self._num_qubits

    @property
    def operations(self) -> tuple[Operation, ...]:
        """The gates in application order (a read-only snapshot)."""
        return tuple(self._operations)

    def __len__(self) -> int:
        return len(self._operations)

    def __iter__(self) -> Iterator[Operation]:
        return iter(self.operations)

    def __repr__(self) -> str:
        body = ", ".join(f"{op.name}{list(op.qubits)}" for op in self._operations)
        return f"Circuit({self._num_qubits}: {body})"

    # --- Generic gate -----------------------------------------------------------------------

    def unitary(self, matrix: ArrayLike, *qubits: int, name: str = "unitary") -> Circuit:
        """Append an arbitrary 2x2 (one qubit) or 4x4 (two qubits) matrix.

        Unitarity is not checked (see D-006).
        """
        return self._add(name, matrix, qubits)

    # --- Named single-qubit gates -----------------------------------------------------------

    def id(self, qubit: int) -> Circuit:
        return self._fixed("id", gates.I, qubit)

    def x(self, qubit: int) -> Circuit:
        return self._fixed("x", gates.X, qubit)

    def y(self, qubit: int) -> Circuit:
        return self._fixed("y", gates.Y, qubit)

    def z(self, qubit: int) -> Circuit:
        return self._fixed("z", gates.Z, qubit)

    def h(self, qubit: int) -> Circuit:
        return self._fixed("h", gates.H, qubit)

    def s(self, qubit: int) -> Circuit:
        return self._fixed("s", gates.S, qubit)

    def t(self, qubit: int) -> Circuit:
        return self._fixed("t", gates.T, qubit)

    def rx(self, theta: float, qubit: int) -> Circuit:
        return self._rotation("rx", gates.rx, theta, qubit)

    def ry(self, theta: float, qubit: int) -> Circuit:
        return self._rotation("ry", gates.ry, theta, qubit)

    def rz(self, theta: float, qubit: int) -> Circuit:
        return self._rotation("rz", gates.rz, theta, qubit)

    # --- Named two-qubit gates --------------------------------------------------------------

    def cx(self, control: int, target: int) -> Circuit:
        return self._fixed("cx", gates.CNOT, control, target)

    cnot = cx

    def cz(self, qubit_a: int, qubit_b: int) -> Circuit:
        return self._fixed("cz", gates.CZ, qubit_a, qubit_b)

    def swap(self, qubit_a: int, qubit_b: int) -> Circuit:
        return self._fixed("swap", gates.SWAP, qubit_a, qubit_b)

    # --- Combining circuits -----------------------------------------------------------------

    def compose(self, other: Circuit) -> Circuit:
        """Return a new circuit: the gates of ``self`` followed by those of ``other``."""
        if not isinstance(other, Circuit):
            raise TypeError(f"can only compose with a Circuit, got {type(other).__name__}")
        if other.num_qubits != self._num_qubits:
            raise ValueError(
                f"cannot compose circuits on {self._num_qubits} and {other.num_qubits} qubits"
            )
        result = self.copy()
        result._operations.extend(other._operations)
        return result

    def inverse(self) -> Circuit:
        """Return the adjoint circuit: gates in reverse order, each conjugate-transposed."""
        result = Circuit(self._num_qubits)
        result._operations = [op.inverse() for op in reversed(self._operations)]
        return result

    def copy(self) -> Circuit:
        result = Circuit(self._num_qubits)
        result._operations = list(self._operations)  # operations are immutable
        return result

    # --- Execution --------------------------------------------------------------------------

    def run(self, initial_state: ArrayLike | str | None = None) -> StateVector:
        """Apply the circuit and return the final state vector.

        ``initial_state`` defaults to ``|0...0>``; it may also be a ket label such as
        ``"01"`` or a state vector of length ``2**num_qubits``. The input is never modified.
        """
        state = self._initial_state(initial_state)
        for op in self._operations:
            if len(op.qubits) == 1:
                state = apply_1q(state, op.matrix, op.qubits[0])
            else:
                state = apply_2q(state, op.matrix, op.qubits[0], op.qubits[1])
        return state

    def to_matrix(self) -> NDArray[np.complex128]:
        """Return the full ``2**n x 2**n`` unitary of the circuit.

        Column ``i`` is the circuit applied to basis state ``i``. This costs O(4**n) memory and
        is meant for tests and small examples only.
        """
        dim = 2**self._num_qubits
        columns = [self.run(np.eye(dim, dtype=np.complex128)[i]) for i in range(dim)]
        return np.stack(columns, axis=1)

    # --- Internals --------------------------------------------------------------------------

    def _check_qubit(self, qubit: int) -> int:
        qubit = operator.index(qubit)
        if not 0 <= qubit < self._num_qubits:
            raise ValueError(f"qubit index {qubit} out of range for {self._num_qubits} qubits")
        return qubit

    def _add(
        self,
        name: str,
        matrix: ArrayLike,
        qubits: tuple[int, ...],
        params: tuple[float, ...] = (),
    ) -> Circuit:
        qubits = tuple(self._check_qubit(q) for q in qubits)
        if len(qubits) not in (1, 2):
            raise ValueError(f"only one- and two-qubit gates are supported, got {len(qubits)}")
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"a gate needs distinct qubits, got {qubits}")
        dim = 2 ** len(qubits)
        u = _read_only(matrix)
        if u.shape != (dim, dim):
            raise ValueError(f"a {len(qubits)}-qubit gate needs shape {(dim, dim)}, got {u.shape}")
        self._operations.append(Operation(name, qubits, u, params))
        return self

    def _fixed(self, name: str, matrix: NDArray[np.complex128], *qubits: int) -> Circuit:
        return self._add(name, matrix, qubits)

    def _rotation(
        self,
        name: str,
        factory: Callable[[float], NDArray[np.complex128]],
        theta: float,
        qubit: int,
    ) -> Circuit:
        theta = float(theta)
        return self._add(name, factory(theta), (qubit,), (theta,))

    def _initial_state(self, initial_state: ArrayLike | str | None) -> StateVector:
        if initial_state is None:
            return zero_state(self._num_qubits)
        if isinstance(initial_state, str):
            state = basis_state(initial_state)
        else:
            state = np.array(initial_state, dtype=np.complex128)  # copy
        if num_qubits(state) != self._num_qubits:
            raise ValueError(
                f"initial state has {num_qubits(state)} qubits, circuit has {self._num_qubits}"
            )
        return state
