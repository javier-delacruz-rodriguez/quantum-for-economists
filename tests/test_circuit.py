import numpy as np
import pytest

from _reference import full_operator_1q, random_state, random_unitary
from qecon import gates
from qecon.circuit import Circuit
from qecon.simulator import apply_1q, apply_2q
from qecon.states import basis_state, zero_state

ATOL = 1e-12


def random_circuit(n: int, depth: int, rng: np.random.Generator) -> Circuit:
    """A random circuit using every gate type, with a fixed seed."""
    circuit = Circuit(n)
    one_qubit = ["id", "x", "y", "z", "h", "s", "t"]
    rotations = ["rx", "ry", "rz"]
    two_qubit = ["cx", "cz", "swap"] if n > 1 else []
    for _ in range(depth):
        kind = rng.choice(one_qubit + rotations + two_qubit + ["unitary"])
        if kind in one_qubit:
            getattr(circuit, kind)(int(rng.integers(n)))
        elif kind in rotations:
            getattr(circuit, kind)(float(rng.uniform(-np.pi, np.pi)), int(rng.integers(n)))
        elif kind in two_qubit:
            a, b = rng.choice(n, size=2, replace=False)
            getattr(circuit, kind)(int(a), int(b))
        else:
            circuit.unitary(random_unitary(2, rng), int(rng.integers(n)))
    return circuit


# --- Construction --------------------------------------------------------------------------


def test_empty_circuit_returns_zero_state():
    circuit = Circuit(3)
    assert len(circuit) == 0
    assert np.array_equal(circuit.run(), zero_state(3))


def test_fluent_interface_returns_same_circuit():
    circuit = Circuit(2)
    assert circuit.h(0) is circuit
    assert circuit.cx(0, 1).rz(0.3, 1) is circuit
    assert [op.name for op in circuit] == ["h", "cx", "rz"]


def test_operations_record_qubits_and_parameters():
    circuit = Circuit(3).ry(0.5, 2).cx(2, 0)
    ry_op, cx_op = circuit.operations
    assert (ry_op.name, ry_op.qubits, ry_op.params) == ("ry", (2,), (0.5,))
    assert (cx_op.name, cx_op.qubits, cx_op.params) == ("cx", (2, 0), ())
    assert np.allclose(ry_op.matrix, gates.ry(0.5))


def test_operations_snapshot_cannot_change_circuit():
    circuit = Circuit(1).h(0)
    assert isinstance(circuit.operations, tuple)
    with pytest.raises(ValueError):
        circuit.operations[0].matrix[0, 0] = 5


def test_stored_matrix_is_a_copy_of_the_input():
    matrix = np.eye(2, dtype=np.complex128)
    circuit = Circuit(1).unitary(matrix, 0)
    matrix[0, 0] = 5
    assert circuit.operations[0].matrix[0, 0] == 1


def test_cnot_is_alias_of_cx():
    assert np.allclose(Circuit(2).x(0).cnot(0, 1).run(), Circuit(2).x(0).cx(0, 1).run())


def test_repr_lists_gates():
    assert repr(Circuit(2).h(0).cx(0, 1)) == "Circuit(2: h[0], cx[0, 1])"


# --- Known states --------------------------------------------------------------------------


def test_bell_state():
    state = Circuit(2).h(0).cx(0, 1).run()
    expected = (basis_state("00") + basis_state("11")) / np.sqrt(2)
    assert np.allclose(state, expected, atol=ATOL)


@pytest.mark.parametrize("n", range(2, 7))
def test_ghz_state(n):
    circuit = Circuit(n).h(0)
    for k in range(n - 1):
        circuit.cx(k, k + 1)
    expected = (basis_state("0" * n) + basis_state("1" * n)) / np.sqrt(2)
    assert np.allclose(circuit.run(), expected, atol=ATOL)


def test_x_gates_prepare_basis_state():
    assert np.allclose(Circuit(3).x(0).x(2).run(), basis_state("101"))


# --- Equivalence with the low-level simulator ----------------------------------------------


@pytest.mark.parametrize("n", range(1, 6))
@pytest.mark.parametrize("seed", range(5))
def test_run_equals_manual_gate_sequence(n, seed):
    rng = np.random.default_rng(seed)
    circuit = random_circuit(n, depth=25, rng=rng)
    state = random_state(n, rng)
    expected = state
    for op in circuit:
        if len(op.qubits) == 1:
            expected = apply_1q(expected, op.matrix, *op.qubits)
        else:
            expected = apply_2q(expected, op.matrix, *op.qubits)
    assert np.allclose(circuit.run(state), expected, atol=ATOL)


# --- Initial states ------------------------------------------------------------------------


def test_initial_state_from_label():
    assert np.allclose(Circuit(2).x(1).run("10"), basis_state("00"))


def test_initial_state_vector_is_not_modified():
    state = random_state(3, np.random.default_rng(1))
    original = state.copy()
    Circuit(3).h(0).cx(0, 2).run(state)
    assert np.array_equal(state, original)


@pytest.mark.parametrize("bad", ["0", "000", np.zeros(8), np.zeros(3)])
def test_rejects_initial_state_of_wrong_size(bad):
    with pytest.raises(ValueError):
        Circuit(2).run(bad)


# --- Inverse, composition, full matrix -----------------------------------------------------


@pytest.mark.parametrize("n", range(1, 6))
def test_circuit_followed_by_inverse_is_identity(n):
    rng = np.random.default_rng(40 + n)
    circuit = random_circuit(n, depth=30, rng=rng)
    state = random_state(n, rng)
    assert np.allclose(circuit.compose(circuit.inverse()).run(state), state, atol=ATOL)


def test_inverse_reverses_order_and_adjusts_names():
    inverse = Circuit(2).s(0).rx(0.3, 1).t(1).cx(0, 1).inverse()
    assert [op.name for op in inverse] == ["cx", "tdg", "rx", "sdg"]
    assert inverse.operations[2].params == (-0.3,)
    assert np.allclose(inverse.operations[2].matrix, gates.rx(-0.3), atol=ATOL)


def test_inverse_of_generic_unitary_toggles_suffix():
    circuit = Circuit(1).unitary(gates.H, 0, name="oracle")
    assert circuit.inverse().operations[0].name == "oracle_dg"
    assert circuit.inverse().inverse().operations[0].name == "oracle"


def test_compose_returns_new_circuit():
    a, b = Circuit(2).h(0), Circuit(2).cx(0, 1)
    c = a.compose(b)
    assert (len(a), len(b), len(c)) == (1, 1, 2)
    assert np.allclose(c.run(), Circuit(2).h(0).cx(0, 1).run(), atol=ATOL)


def test_copy_is_independent():
    a = Circuit(1).h(0)
    b = a.copy().x(0)
    assert (len(a), len(b)) == (1, 2)


def test_compose_rejects_mismatched_circuits():
    with pytest.raises(ValueError):
        Circuit(2).compose(Circuit(3))
    with pytest.raises(TypeError):
        Circuit(2).compose("not a circuit")


@pytest.mark.parametrize("n", range(1, 5))
def test_to_matrix_is_unitary_and_consistent_with_run(n):
    rng = np.random.default_rng(60 + n)
    circuit = random_circuit(n, depth=20, rng=rng)
    u = circuit.to_matrix()
    assert np.allclose(u.conj().T @ u, np.eye(2**n), atol=ATOL)
    state = random_state(n, rng)
    assert np.allclose(u @ state, circuit.run(state), atol=ATOL)


def test_to_matrix_of_single_gate_matches_kron_reference():
    assert np.allclose(Circuit(3).h(1).to_matrix(), full_operator_1q(gates.H, 1, 3), atol=ATOL)


# --- Validation ----------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, -2, 1.0, True])
def test_rejects_invalid_qubit_count(n):
    with pytest.raises(ValueError):
        Circuit(n)


@pytest.mark.parametrize("qubit", [-1, 2])
def test_rejects_out_of_range_qubit(qubit):
    with pytest.raises(ValueError):
        Circuit(2).h(qubit)


def test_rejects_same_qubit_twice():
    with pytest.raises(ValueError):
        Circuit(2).cx(1, 1)


def test_rejects_non_integer_qubit():
    with pytest.raises(TypeError):
        Circuit(2).x(0.0)


@pytest.mark.parametrize(
    ("matrix", "qubits"),
    [(np.eye(4), (0,)), (np.eye(2), (0, 1)), (np.eye(8), (0, 1, 2)), (np.eye(2), ())],
)
def test_unitary_rejects_wrong_shape_or_arity(matrix, qubits):
    with pytest.raises(ValueError):
        Circuit(3).unitary(matrix, *qubits)


def test_failed_append_leaves_circuit_unchanged():
    circuit = Circuit(2).h(0)
    with pytest.raises(ValueError):
        circuit.cx(0, 5)
    assert len(circuit) == 1
