import numpy as np
import pytest

from qecon.states import basis_state, zero_state


@pytest.mark.parametrize("n", range(1, 7))
def test_zero_state_is_normalised_basis_vector(n):
    state = zero_state(n)
    assert state.shape == (2**n,)
    assert state.dtype == np.complex128
    assert state[0] == 1
    assert np.isclose(np.linalg.norm(state), 1.0)


@pytest.mark.parametrize("n", range(1, 7))
def test_all_zeros_label_matches_zero_state(n):
    assert np.array_equal(basis_state("0" * n), zero_state(n))


@pytest.mark.parametrize(("label", "index"), [("1", 1), ("011", 3), ("100", 4), ("1101", 13)])
def test_basis_state_label_is_read_as_a_ket(label, index):
    expected = np.zeros(2 ** len(label), dtype=np.complex128)
    expected[index] = 1
    assert np.array_equal(basis_state(label), expected)


@pytest.mark.parametrize("n", [0, -1, 1.5, True, "2"])
def test_zero_state_rejects_invalid_qubit_count(n):
    with pytest.raises(ValueError):
        zero_state(n)


@pytest.mark.parametrize("label", ["", "012", "1_0", " 01", "+1", 101])
def test_basis_state_rejects_invalid_labels(label):
    with pytest.raises(ValueError):
        basis_state(label)
