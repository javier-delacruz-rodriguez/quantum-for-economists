"""Measurement in the computational basis (Born rule) and expectation values.

Outcome indices and bit strings follow the little-endian convention (D-002). When a subset
``qubits = (q_0', q_1', ...)`` is measured, ``qubits[0]`` is the least significant bit of the
outcome index, and bit strings are written as kets, ``qubits[-1]`` first. This matches Qiskit's
``Statevector.probabilities(qargs)`` and its counts dictionaries.

Randomness always goes through a ``numpy.random.Generator``. Every sampling function accepts
``rng`` as a Generator, an integer seed, or ``None`` (fresh entropy); pass a seed for
reproducible results.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qecon import gates
from qecon.simulator import apply_1q, num_qubits
from qecon.states import StateVector

RNGLike = np.random.Generator | int | None

NORM_TOL = 1e-9
_PAULIS = {"I": gates.I, "X": gates.X, "Y": gates.Y, "Z": gates.Z}


# --- Helpers -----------------------------------------------------------------------------------


def _as_state(state: ArrayLike) -> tuple[StateVector, int]:
    psi = np.asarray(state, dtype=np.complex128)
    return psi, num_qubits(psi)


def _check_qubits(qubits: Iterable[int] | None, n: int) -> tuple[int, ...]:
    if qubits is None:
        return tuple(range(n))
    qs = tuple(operator.index(q) for q in qubits)
    if not qs:
        raise ValueError("at least one qubit must be measured")
    if any(not 0 <= q < n for q in qs):
        raise ValueError(f"qubit indices {qs} out of range for {n} qubits")
    if len(set(qs)) != len(qs):
        raise ValueError(f"qubit indices must be distinct, got {qs}")
    return qs


def _check_normalised(psi: StateVector) -> None:
    norm = np.linalg.norm(psi)
    if abs(norm - 1.0) > NORM_TOL:
        raise ValueError(f"state is not normalised (norm = {norm:.12g})")


# --- Probabilities -----------------------------------------------------------------------------


def probabilities(state: ArrayLike, qubits: Iterable[int] | None = None) -> NDArray[np.float64]:
    """Return Born-rule probabilities ``|<x|psi>|^2`` of measuring ``qubits``.

    With ``qubits=None`` all qubits are measured and entry ``i`` is the probability of basis
    state ``i``. Otherwise the other qubits are marginalised out and entry ``j`` corresponds to
    the outcome whose bit ``i`` is the value of ``qubits[i]``.
    """
    psi, n = _as_state(state)
    qs = _check_qubits(qubits, n)
    p = np.abs(psi) ** 2
    if qs == tuple(range(n)):
        return p
    # Move the measured axes to the front, most significant outcome bit first, then sum the rest.
    keep = [n - 1 - q for q in reversed(qs)]
    tensor = np.moveaxis(p.reshape((2,) * n), keep, range(len(keep)))
    return tensor.reshape(2 ** len(qs), -1).sum(axis=1)


# --- Sampling ----------------------------------------------------------------------------------


def sample(
    state: ArrayLike,
    shots: int,
    rng: RNGLike = None,
    qubits: Iterable[int] | None = None,
) -> NDArray[np.int64]:
    """Simulate ``shots`` independent measurements and return the outcome indices."""
    shots = operator.index(shots)
    if shots < 1:
        raise ValueError(f"shots must be a positive integer, got {shots}")
    psi, _ = _as_state(state)
    _check_normalised(psi)
    p = probabilities(psi, qubits)
    generator = np.random.default_rng(rng)
    return generator.choice(p.size, size=shots, p=p / p.sum())


def counts(
    state: ArrayLike,
    shots: int,
    rng: RNGLike = None,
    qubits: Iterable[int] | None = None,
) -> dict[str, int]:
    """Like ``sample`` but return a ``{bit string: count}`` dictionary (ket order, sorted)."""
    psi, n = _as_state(state)
    width = len(_check_qubits(qubits, n))
    outcomes = sample(psi, shots, rng, qubits)
    values, freq = np.unique(outcomes, return_counts=True)
    return {format(int(v), f"0{width}b"): int(c) for v, c in zip(values, freq, strict=True)}


# --- Projective measurement of one qubit -------------------------------------------------------


def collapse(state: ArrayLike, qubit: int, outcome: int) -> tuple[float, StateVector]:
    """Return ``(probability, post-measurement state)`` for ``outcome`` on ``qubit``.

    The post-measurement state is the projection onto ``qubit = outcome``, renormalised.
    Raises ``ValueError`` if the outcome has zero probability.
    """
    psi, n = _as_state(state)
    (qubit,) = _check_qubits([qubit], n)
    if outcome not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got {outcome!r}")
    projected = psi.reshape((2,) * n).copy()
    index: list[slice | int] = [slice(None)] * n
    index[n - 1 - qubit] = 1 - outcome
    projected[tuple(index)] = 0
    prob = float(np.sum(np.abs(projected) ** 2))
    if prob <= NORM_TOL**2:
        raise ValueError(f"outcome {outcome} on qubit {qubit} has zero probability")
    return prob, projected.reshape(-1) / np.sqrt(prob)


def measure_qubit(state: ArrayLike, qubit: int, rng: RNGLike = None) -> tuple[int, StateVector]:
    """Measure one qubit: draw an outcome with the Born rule and return it with the new state."""
    psi, _ = _as_state(state)
    _check_normalised(psi)
    p_one = probabilities(psi, [qubit])[1]
    outcome = int(np.random.default_rng(rng).random() < p_one)
    _, post = collapse(psi, qubit, outcome)
    return outcome, post


# --- Expectation values ------------------------------------------------------------------------


def expectation(state: ArrayLike, pauli: str) -> float:
    """Return ``<psi| P |psi>`` for a Pauli string such as ``"ZZI"``.

    The string is read like a ket: its rightmost character acts on qubit 0, as in Qiskit's
    ``Pauli`` labels. Pauli strings are Hermitian, so the result is real.
    """
    psi, n = _as_state(state)
    if not isinstance(pauli, str) or len(pauli) != n or set(pauli) - set(_PAULIS):
        raise ValueError(f"expected a Pauli string of length {n} over 'IXYZ', got {pauli!r}")
    phi = psi
    for qubit, label in enumerate(reversed(pauli)):
        if label != "I":
            phi = apply_1q(phi, _PAULIS[label], qubit)
    return float(np.real(np.vdot(psi, phi)))


def expectation_diagonal(state: ArrayLike, values: ArrayLike) -> float:
    """Return ``<psi| D |psi>`` for a diagonal observable ``D = diag(values)``.

    This is ``sum_x p(x) values[x]``: the expected value of a classical function of the
    measured bit string (e.g. a QUBO cost).
    """
    psi, n = _as_state(state)
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (2**n,):
        raise ValueError(f"values must have shape {(2**n,)}, got {v.shape}")
    return float(np.dot(probabilities(psi), v))
