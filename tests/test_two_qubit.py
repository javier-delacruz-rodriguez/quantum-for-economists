import numpy as np
import pytest

from _reference import full_operator_1q, full_operator_2q, random_state, random_unitary
from qecon.gates import CNOT, CZ, SWAP, H, I, S, X, Y, Z, controlled, ry
from qecon.simulator import apply_1q, apply_2q
from qecon.states import basis_state, zero_state

ATOL = 1e-12
GATES_2Q = {
    "CNOT": CNOT,
    "CZ": CZ,
    "SWAP": SWAP,
    "C-ry": controlled(ry(0.77)),
    "haar": random_unitary(4, np.random.default_rng(3)),
}
PAIR_CASES = [(n, a, b) for n in range(2, 6) for a in range(n) for b in range(n) if a != b]


# --- Gate matrices -------------------------------------------------------------------------


@pytest.mark.parametrize("name", GATES_2Q)
def test_two_qubit_gates_are_unitary(name):
    u = GATES_2Q[name]
    assert np.allclose(u.conj().T @ u, np.eye(4), atol=ATOL)


@pytest.mark.parametrize("gate", [CNOT, CZ, SWAP])
def test_fixed_two_qubit_gates_are_read_only(gate):
    with pytest.raises(ValueError):
        gate[0, 0] = 5


def test_controlled_builds_block_diagonal_matrix():
    u = controlled(Y)
    assert np.allclose(u[:2, :2], I)
    assert np.allclose(u[2:, 2:], Y)
    assert np.allclose(u[:2, 2:], 0) and np.allclose(u[2:, :2], 0)


def test_controlled_rejects_wrong_shape():
    with pytest.raises(ValueError):
        controlled(np.eye(4))


def test_cz_is_hadamard_conjugated_cnot():
    assert np.allclose(np.kron(I, H) @ CNOT @ np.kron(I, H), CZ, atol=ATOL)


# --- Truth tables (qubit_a is the control) -------------------------------------------------


@pytest.mark.parametrize(
    ("control", "target", "before", "after"),
    [
        # |q1 q0>, control = q1, target = q0
        (1, 0, "00", "00"),
        (1, 0, "01", "01"),
        (1, 0, "10", "11"),
        (1, 0, "11", "10"),
        # control = q0, target = q1
        (0, 1, "00", "00"),
        (0, 1, "01", "11"),
        (0, 1, "10", "10"),
        (0, 1, "11", "01"),
        # non-adjacent qubits on 3 qubits: control = q0, target = q2
        (0, 2, "001", "101"),
        (0, 2, "100", "100"),
        (2, 0, "100", "101"),
    ],
)
def test_cnot_truth_table(control, target, before, after):
    result = apply_2q(basis_state(before), CNOT, control, target)
    assert np.allclose(result, basis_state(after))


@pytest.mark.parametrize("label", ["00", "01", "10", "11"])
def test_cz_only_flips_sign_of_11(label):
    result = apply_2q(basis_state(label), CZ, 0, 1)
    sign = -1 if label == "11" else 1
    assert np.allclose(result, sign * basis_state(label))


@pytest.mark.parametrize(("before", "after"), [("001", "100"), ("011", "110"), ("010", "010")])
def test_swap_exchanges_qubits(before, after):
    assert np.allclose(apply_2q(basis_state(before), SWAP, 0, 2), basis_state(after))


# --- Structural identities on random states ------------------------------------------------


@pytest.mark.parametrize(("n", "a", "b"), PAIR_CASES)
def test_cz_is_symmetric(n, a, b):
    state = random_state(n, np.random.default_rng(21))
    assert np.allclose(apply_2q(state, CZ, a, b), apply_2q(state, CZ, b, a), atol=ATOL)


@pytest.mark.parametrize(("n", "a", "b"), PAIR_CASES)
def test_swap_is_symmetric(n, a, b):
    state = random_state(n, np.random.default_rng(22))
    assert np.allclose(apply_2q(state, SWAP, a, b), apply_2q(state, SWAP, b, a), atol=ATOL)


@pytest.mark.parametrize(("n", "a", "b"), PAIR_CASES)
def test_swap_equals_three_alternating_cnots(n, a, b):
    state = random_state(n, np.random.default_rng(23))
    via_cnots = apply_2q(apply_2q(apply_2q(state, CNOT, a, b), CNOT, b, a), CNOT, a, b)
    assert np.allclose(apply_2q(state, SWAP, a, b), via_cnots, atol=ATOL)


@pytest.mark.parametrize(("n", "a", "b"), PAIR_CASES)
def test_hadamards_reverse_cnot(n, a, b):
    state = random_state(n, np.random.default_rng(24))

    def hadamard_both(psi):
        return apply_1q(apply_1q(psi, H, a), H, b)

    reversed_cnot = hadamard_both(apply_2q(hadamard_both(state), CNOT, a, b))
    assert np.allclose(reversed_cnot, apply_2q(state, CNOT, b, a), atol=ATOL)


@pytest.mark.parametrize(("n", "a", "b"), PAIR_CASES)
def test_tensor_product_gate_equals_two_single_qubit_gates(n, a, b):
    # (A ⊗ B) on (a, b) must equal A on a followed by B on b: this ties the 4x4 basis
    # convention (D-007) to the single-qubit simulator.
    state = random_state(n, np.random.default_rng(25))
    gate_a, gate_b = S @ H, ry(0.4) @ Z
    expected = apply_1q(apply_1q(state, gate_a, a), gate_b, b)
    assert np.allclose(apply_2q(state, np.kron(gate_a, gate_b), a, b), expected, atol=ATOL)


# --- Reference implementation --------------------------------------------------------------


@pytest.mark.parametrize(("n", "a", "b"), PAIR_CASES)
@pytest.mark.parametrize("gate_name", GATES_2Q)
def test_matches_brute_force_reference(n, a, b, gate_name):
    gate = GATES_2Q[gate_name]
    state = random_state(n, np.random.default_rng(100 * n + 10 * a + b))
    expected = full_operator_2q(gate, a, b, n) @ state
    result = apply_2q(state, gate, a, b)
    assert result.shape == (2**n,)
    assert np.allclose(result, expected, atol=ATOL)


@pytest.mark.parametrize(("n", "a", "b"), [(3, 0, 2), (4, 3, 1)])
def test_reference_agrees_with_kron_for_product_gates(n, a, b):
    # Sanity check of the reference itself against the independent Kronecker construction.
    gate = np.kron(X, H)
    expected = full_operator_1q(X, a, n) @ full_operator_1q(H, b, n)
    assert np.allclose(full_operator_2q(gate, a, b, n), expected, atol=ATOL)


# --- Bell state and API contract -----------------------------------------------------------


def test_hadamard_then_cnot_gives_bell_state():
    state = apply_2q(apply_1q(zero_state(2), H, 0), CNOT, 0, 1)
    bell = (basis_state("00") + basis_state("11")) / np.sqrt(2)
    assert np.allclose(state, bell, atol=ATOL)


def test_input_state_is_not_modified():
    state = random_state(3, np.random.default_rng(5))
    original = state.copy()
    apply_2q(state, CNOT, 0, 2)
    assert np.array_equal(state, original)


@pytest.mark.parametrize(("a", "b"), [(1, 1), (-1, 0), (0, 3)])
def test_rejects_invalid_qubit_pairs(a, b):
    with pytest.raises(ValueError):
        apply_2q(zero_state(3), CNOT, a, b)


def test_rejects_wrong_gate_shape():
    with pytest.raises(ValueError):
        apply_2q(zero_state(3), X, 0, 1)
