import numpy as np
import pytest

from qecon.gates import H, I, S, T, X, Y, Z, rx, ry, rz

ATOL = 1e-12
FIXED_GATES = {"I": I, "X": X, "Y": Y, "Z": Z, "H": H, "S": S, "T": T}
ANGLES = [0.0, 0.37, np.pi / 2, np.pi, -2.1, 2 * np.pi]


def assert_unitary(u):
    assert u.shape == (2, 2)
    assert np.allclose(u.conj().T @ u, I, atol=ATOL)


@pytest.mark.parametrize("name", FIXED_GATES)
def test_fixed_gates_are_unitary(name):
    assert_unitary(FIXED_GATES[name])


@pytest.mark.parametrize("rotation", [rx, ry, rz])
@pytest.mark.parametrize("theta", ANGLES)
def test_rotations_are_unitary(rotation, theta):
    assert_unitary(rotation(theta))


@pytest.mark.parametrize("name", FIXED_GATES)
def test_fixed_gates_are_read_only(name):
    with pytest.raises(ValueError):
        FIXED_GATES[name][0, 0] = 5


@pytest.mark.parametrize(
    ("lhs", "rhs"),
    [
        (H @ H, I),
        (X @ X, I),
        (Y @ Y, I),
        (Z @ Z, I),
        (S @ S, Z),
        (T @ T, S),
        (H @ X @ H, Z),
        (H @ Z @ H, X),
        (X @ Y, 1j * Z),
        (Y @ Z, 1j * X),
        (Z @ X, 1j * Y),
    ],
)
def test_algebraic_identities(lhs, rhs):
    assert np.allclose(lhs, rhs, atol=ATOL)


@pytest.mark.parametrize(("rotation", "pauli"), [(rx, X), (ry, Y), (rz, Z)])
def test_rotation_by_pi_is_pauli_up_to_phase(rotation, pauli):
    assert np.allclose(rotation(np.pi), -1j * pauli, atol=ATOL)


@pytest.mark.parametrize("rotation", [rx, ry, rz])
def test_rotation_by_two_pi_is_minus_identity(rotation):
    assert np.allclose(rotation(2 * np.pi), -I, atol=ATOL)


@pytest.mark.parametrize("rotation", [rx, ry, rz])
def test_rotation_angles_add(rotation):
    assert np.allclose(rotation(0.4) @ rotation(1.1), rotation(1.5), atol=ATOL)


@pytest.mark.parametrize(("rotation", "pauli"), [(rx, X), (ry, Y), (rz, Z)])
def test_rotation_matches_matrix_exponential(rotation, pauli):
    # exp(-i theta P / 2) via the eigendecomposition of the Hermitian matrix P.
    theta = 0.83
    eigvals, eigvecs = np.linalg.eigh(pauli)
    expected = eigvecs @ np.diag(np.exp(-1j * theta * eigvals / 2)) @ eigvecs.conj().T
    assert np.allclose(rotation(theta), expected, atol=ATOL)


def test_rz_equals_phase_gate_up_to_global_phase():
    theta = 0.9
    phase_gate = np.diag([1, np.exp(1j * theta)])
    assert np.allclose(rz(theta), np.exp(-1j * theta / 2) * phase_gate, atol=ATOL)
