import numpy as np
import pytest

from _reference import full_operator_1q, random_state, random_unitary
from qecon.gates import H, S, T, X, Y, Z, rx, ry, rz
from qecon.simulator import apply_1q, num_qubits
from qecon.states import basis_state, zero_state

ATOL = 1e-12
GATES = {
    "X": X,
    "Y": Y,
    "Z": Z,
    "H": H,
    "S": S,
    "T": T,
    "rx": rx(0.37),
    "ry": ry(1.2),
    "rz": rz(-2.1),
    "haar": random_unitary(2, np.random.default_rng(7)),
}
QUBIT_CASES = [(n, k) for n in range(1, 6) for k in range(n)]


def test_x_flips_single_qubit():
    assert np.allclose(apply_1q(basis_state("0"), X, 0), basis_state("1"))


@pytest.mark.parametrize(("qubit", "label"), [(0, "001"), (1, "010"), (2, "100")])
def test_qubit_ordering_is_little_endian(qubit, label):
    assert np.allclose(apply_1q(zero_state(3), X, qubit), basis_state(label))


def test_hadamard_creates_uniform_superposition():
    plus = np.array([1, 1]) / np.sqrt(2)
    assert np.allclose(apply_1q(zero_state(1), H, 0), plus, atol=ATOL)


@pytest.mark.parametrize(("n", "qubit"), QUBIT_CASES)
@pytest.mark.parametrize("gate_name", GATES)
def test_matches_kronecker_reference(n, qubit, gate_name):
    gate = GATES[gate_name]
    state = random_state(n, np.random.default_rng(1234 + 10 * n + qubit))
    expected = full_operator_1q(gate, qubit, n) @ state
    result = apply_1q(state, gate, qubit)
    assert result.shape == (2**n,)
    assert np.allclose(result, expected, atol=ATOL)


@pytest.mark.parametrize(("n", "qubit"), QUBIT_CASES)
def test_preserves_norm(n, qubit):
    state = random_state(n, np.random.default_rng(99))
    result = apply_1q(state, GATES["haar"], qubit)
    assert np.isclose(np.linalg.norm(result), 1.0, atol=ATOL)


def test_input_state_is_not_modified():
    state = random_state(3, np.random.default_rng(5))
    original = state.copy()
    apply_1q(state, H, 1)
    assert np.array_equal(state, original)


def test_gates_on_different_qubits_commute():
    state = random_state(4, np.random.default_rng(11))
    a = apply_1q(apply_1q(state, H, 0), T, 3)
    b = apply_1q(apply_1q(state, T, 3), H, 0)
    assert np.allclose(a, b, atol=ATOL)


@pytest.mark.parametrize(("length", "n"), [(2, 1), (8, 3), (32, 5)])
def test_num_qubits(length, n):
    assert num_qubits(np.zeros(length)) == n


@pytest.mark.parametrize("bad", [np.zeros(1), np.zeros(3), np.zeros(6), np.zeros((2, 2))])
def test_num_qubits_rejects_invalid_shapes(bad):
    with pytest.raises(ValueError):
        num_qubits(bad)


@pytest.mark.parametrize("qubit", [-1, 3])
def test_rejects_out_of_range_qubit(qubit):
    with pytest.raises(ValueError):
        apply_1q(zero_state(3), X, qubit)


def test_rejects_non_integer_qubit():
    with pytest.raises(TypeError):
        apply_1q(zero_state(3), X, 1.0)


def test_rejects_wrong_gate_shape():
    with pytest.raises(ValueError):
        apply_1q(zero_state(2), np.eye(4), 0)
