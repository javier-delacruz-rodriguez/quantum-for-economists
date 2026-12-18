"""Cross-validation of the simulator against Qiskit.

Qiskit is an optional dependency (D-001): these tests are skipped when it is not installed.
Install it with ``pip install -e ".[dev,qiskit]"``. The translation to Qiskit lives here, in the
tests, so that the ``qecon`` package itself never imports Qiskit.
"""

from itertools import combinations

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Pauli, Statevector, entropy, partial_trace  # noqa: E402

from _reference import random_unitary  # noqa: E402
from qecon.circuit import Circuit  # noqa: E402
from qecon.entanglement import (  # noqa: E402
    bell_circuit,
    entanglement_entropy,
    ghz_circuit,
    reduced_density_matrix,
)
from qecon.measurement import expectation, probabilities  # noqa: E402
from qecon.states import basis_state  # noqa: E402

ATOL = 1e-10
NAMED_1Q = {"id", "x", "y", "z", "h", "s", "t", "sdg", "tdg"}
ROTATIONS = {"rx", "ry", "rz"}
NAMED_2Q = {"cx", "cz", "swap"}


def to_qiskit(circuit: Circuit) -> QuantumCircuit:
    """Translate a qecon circuit gate by gate into a Qiskit circuit."""
    qc = QuantumCircuit(circuit.num_qubits)
    for op in circuit:
        if op.name in NAMED_1Q | NAMED_2Q:
            getattr(qc, op.name)(*op.qubits)
        elif op.name in ROTATIONS:
            getattr(qc, op.name)(*op.params, *op.qubits)
        elif len(op.qubits) == 1:
            qc.unitary(op.matrix, list(op.qubits))
        else:
            # Our 4x4 matrices use the basis |a b> with `a` most significant (D-007); Qiskit
            # reads gate matrices little-endian in their qargs, so `a` must be the *last* qarg.
            a, b = op.qubits
            qc.unitary(op.matrix, [b, a])
    return qc


def random_circuit(n: int, depth: int, rng: np.random.Generator) -> Circuit:
    circuit = Circuit(n)
    one = ["id", "x", "y", "z", "h", "s", "t"]
    rot = ["rx", "ry", "rz"]
    two = ["cx", "cz", "swap", "u2q"] if n > 1 else []
    for _ in range(depth):
        kind = rng.choice(one + rot + two + ["u1q"])
        if kind in one:
            getattr(circuit, kind)(int(rng.integers(n)))
        elif kind in rot:
            getattr(circuit, kind)(float(rng.uniform(-np.pi, np.pi)), int(rng.integers(n)))
        elif kind == "u1q":
            circuit.unitary(random_unitary(2, rng), int(rng.integers(n)))
        else:
            a, b = (int(q) for q in rng.choice(n, size=2, replace=False))
            if kind == "u2q":
                circuit.unitary(random_unitary(4, rng), a, b)
            else:
                getattr(circuit, kind)(a, b)
    return circuit


def qiskit_state(circuit: Circuit) -> np.ndarray:
    return Statevector(to_qiskit(circuit)).data


RANDOM_CASES = [(n, seed) for n in range(1, 7) for seed in range(40)]  # 240 circuits


# --- States --------------------------------------------------------------------------------


@pytest.mark.parametrize("label", ["0", "1", "01", "10", "110", "0101", "10011"])
def test_basis_state_matches_from_label(label):
    assert np.allclose(basis_state(label), Statevector.from_label(label).data)


@pytest.mark.parametrize(("n", "seed"), RANDOM_CASES)
def test_random_circuits_match_qiskit_exactly(n, seed):
    # Same gate definitions (including R_P(θ) = exp(-iθP/2)), so the states agree exactly,
    # global phase included.
    circuit = random_circuit(n, depth=30, rng=np.random.default_rng(seed))
    assert np.allclose(circuit.run(), qiskit_state(circuit), atol=ATOL)


@pytest.mark.parametrize("seed", range(10))
def test_inverse_matches_qiskit_inverse(seed):
    circuit = random_circuit(4, depth=20, rng=np.random.default_rng(1000 + seed))
    expected = Statevector(to_qiskit(circuit).inverse()).data
    assert np.allclose(circuit.inverse().run(), expected, atol=ATOL)


def test_two_qubit_unitary_convention_is_not_symmetric():
    # Guard against a translation that happens to work only for symmetric gates.
    circuit = Circuit(3).h(0).ry(0.4, 2).unitary(random_unitary(4, np.random.default_rng(5)), 0, 2)
    assert np.allclose(circuit.run(), qiskit_state(circuit), atol=ATOL)


@pytest.mark.parametrize("kind", ["phi+", "phi-", "psi+", "psi-"])
def test_bell_states_match_qiskit(kind):
    assert np.allclose(bell_circuit(kind).run(), qiskit_state(bell_circuit(kind)), atol=ATOL)


@pytest.mark.parametrize("n", range(2, 7))
def test_ghz_matches_qiskit(n):
    assert np.allclose(ghz_circuit(n).run(), qiskit_state(ghz_circuit(n)), atol=ATOL)


# --- Measurement ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_marginal_probabilities_match_qiskit(seed):
    rng = np.random.default_rng(2000 + seed)
    circuit = random_circuit(5, depth=30, rng=rng)
    state = circuit.run()
    sv = Statevector(to_qiskit(circuit))
    for size in (1, 2, 3, 5):
        qubits = [int(q) for q in rng.permutation(5)[:size]]
        assert np.allclose(probabilities(state, qubits), sv.probabilities(qubits), atol=ATOL)


@pytest.mark.parametrize("seed", range(10))
def test_pauli_expectations_match_qiskit(seed):
    rng = np.random.default_rng(3000 + seed)
    circuit = random_circuit(4, depth=30, rng=rng)
    state = circuit.run()
    sv = Statevector(to_qiskit(circuit))
    for _ in range(10):
        label = "".join(rng.choice(list("IXYZ"), size=4))
        expected = sv.expectation_value(Pauli(label)).real
        assert np.isclose(expectation(state, label), expected, atol=ATOL)


# --- Entanglement --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_entropy_and_reduced_state_match_qiskit(seed):
    circuit = random_circuit(4, depth=30, rng=np.random.default_rng(4000 + seed))
    state = circuit.run()
    sv = Statevector(to_qiskit(circuit))
    for size in (1, 2, 3):
        for subset in combinations(range(4), size):
            traced_out = [q for q in range(4) if q not in subset]
            rho = partial_trace(sv, traced_out)  # Qiskit keeps the remaining qubits in order
            assert np.allclose(reduced_density_matrix(state, subset), rho.data, atol=ATOL)
            assert np.isclose(entanglement_entropy(state, subset), entropy(rho, base=2), atol=1e-8)
