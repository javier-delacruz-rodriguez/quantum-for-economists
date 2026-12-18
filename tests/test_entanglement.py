from functools import reduce
from itertools import combinations

import numpy as np
import pytest

from _reference import random_state, random_unitary
from qecon.circuit import Circuit
from qecon.entanglement import (
    BELL_STATES,
    bell_circuit,
    bipartition_matrix,
    entanglement_entropy,
    ghz_circuit,
    reduced_density_matrix,
    schmidt_coefficients,
    schmidt_rank,
)
from qecon.measurement import counts, probabilities
from qecon.states import basis_state

ATOL = 1e-10
SQRT_HALF = 1 / np.sqrt(2)


def proper_subsets(n):
    return [s for size in range(1, n) for s in combinations(range(n), size)]


def random_product_state(n, rng):
    singles = [random_state(1, rng) for _ in range(n)]
    return reduce(np.kron, singles)


# --- Bell and GHZ states -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "plus", "minus", "sign"),
    [
        ("phi+", "00", "11", 1),
        ("phi-", "00", "11", -1),
        ("psi+", "01", "10", 1),
        ("psi-", "01", "10", -1),
    ],
)
def test_bell_states_are_exact(kind, plus, minus, sign):
    expected = SQRT_HALF * (basis_state(plus) + sign * basis_state(minus))
    assert np.allclose(bell_circuit(kind).run(), expected, atol=ATOL)


def test_bell_states_form_an_orthonormal_basis():
    basis = np.stack([bell_circuit(kind).run() for kind in BELL_STATES], axis=1)
    assert np.allclose(basis.conj().T @ basis, np.eye(4), atol=ATOL)


@pytest.mark.parametrize("n", range(2, 8))
def test_ghz_state(n):
    expected = SQRT_HALF * (basis_state("0" * n) + basis_state("1" * n))
    assert np.allclose(ghz_circuit(n).run(), expected, atol=ATOL)


@pytest.mark.parametrize("n", [3, 5])
def test_measured_ghz_bits_are_always_equal(n):
    result = counts(ghz_circuit(n).run(), 5_000, rng=n)
    assert set(result) == {"0" * n, "1" * n}


def test_invalid_bell_and_ghz_arguments():
    with pytest.raises(ValueError):
        bell_circuit("phi")
    with pytest.raises(ValueError):
        ghz_circuit(1)


# --- Schmidt decomposition -----------------------------------------------------------------


@pytest.mark.parametrize("kind", BELL_STATES)
def test_bell_states_are_maximally_entangled(kind):
    state = bell_circuit(kind).run()
    assert np.allclose(schmidt_coefficients(state, [0]), [SQRT_HALF, SQRT_HALF], atol=ATOL)
    assert schmidt_rank(state, [0]) == 2
    assert np.isclose(entanglement_entropy(state, [0]), 1.0, atol=ATOL)


@pytest.mark.parametrize("n", range(2, 6))
def test_product_states_have_no_entanglement(n):
    state = random_product_state(n, np.random.default_rng(n))
    for subset in proper_subsets(n):
        assert schmidt_rank(state, subset) == 1
        assert np.isclose(entanglement_entropy(state, subset), 0.0, atol=ATOL)


@pytest.mark.parametrize("n", range(3, 6))
def test_ghz_has_one_bit_across_every_cut(n):
    state = ghz_circuit(n).run()
    for subset in proper_subsets(n):
        assert schmidt_rank(state, subset) == 2
        assert np.isclose(entanglement_entropy(state, subset), 1.0, atol=ATOL)


def test_cnot_creates_entanglement_from_a_product_state():
    before = Circuit(2).h(0).run()
    after = Circuit(2).h(0).cx(0, 1).run()
    assert np.isclose(entanglement_entropy(before, [0]), 0.0, atol=ATOL)
    assert np.isclose(entanglement_entropy(after, [0]), 1.0, atol=ATOL)


@pytest.mark.parametrize("n", range(2, 6))
def test_entropy_is_symmetric_and_bounded(n):
    state = random_state(n, np.random.default_rng(100 + n))
    for subset in proper_subsets(n):
        rest = [q for q in range(n) if q not in subset]
        s_a = entanglement_entropy(state, subset)
        assert np.isclose(s_a, entanglement_entropy(state, rest), atol=ATOL)
        assert -ATOL <= s_a <= min(len(subset), len(rest)) + ATOL


def test_schmidt_coefficients_are_sorted_and_normalised():
    lam = schmidt_coefficients(random_state(5, np.random.default_rng(1)), [0, 3])
    assert np.all(np.diff(lam) <= 0)
    assert np.isclose(np.sum(lam**2), 1.0, atol=ATOL)


def test_local_unitaries_do_not_change_entanglement():
    rng = np.random.default_rng(2)
    state = random_state(4, rng)
    local = Circuit(4)
    for q in range(4):
        local.unitary(random_unitary(2, rng), q)
    evolved = local.run(state)
    for subset in proper_subsets(4):
        assert np.allclose(
            schmidt_coefficients(state, subset), schmidt_coefficients(evolved, subset), atol=ATOL
        )


def test_whole_system_has_zero_entropy():
    state = random_state(3, np.random.default_rng(3))
    assert np.isclose(entanglement_entropy(state, [0, 1, 2]), 0.0, atol=ATOL)


def test_entropy_in_nats():
    assert np.isclose(entanglement_entropy(bell_circuit().run(), [1], base=np.e), np.log(2))


def test_bipartition_matrix_rows_follow_subsystem_order():
    state = basis_state("001")  # q0 = 1
    assert bipartition_matrix(state, [0, 2])[0b01, 0] == 1
    assert bipartition_matrix(state, [2, 0])[0b10, 0] == 1


# --- Reduced density matrix ----------------------------------------------------------------


@pytest.mark.parametrize("subset", [(0,), (2,), (0, 1), (3, 1), (2, 0, 3)])
def test_reduced_density_matrix_is_a_valid_density_matrix(subset):
    state = random_state(4, np.random.default_rng(4))
    rho = reduced_density_matrix(state, subset)
    eigenvalues = np.linalg.eigvalsh(rho)
    assert np.isclose(np.trace(rho).real, 1.0, atol=ATOL)
    assert np.allclose(rho, rho.conj().T, atol=ATOL)
    assert np.all(eigenvalues > -ATOL)
    # Its diagonal holds the marginal measurement probabilities.
    assert np.allclose(np.diag(rho).real, probabilities(state, subset), atol=ATOL)
    # Its eigenvalues are the squared Schmidt coefficients, so purity = sum of lambda^4.
    lam = schmidt_coefficients(state, subset)
    assert np.isclose(np.trace(rho @ rho).real, np.sum(lam**4), atol=ATOL)


def test_reduced_state_of_bell_qubit_is_maximally_mixed():
    assert np.allclose(reduced_density_matrix(bell_circuit().run(), [1]), np.eye(2) / 2)


def test_reduced_state_of_product_is_pure():
    a, b = random_state(1, np.random.default_rng(5)), random_state(1, np.random.default_rng(6))
    rho = reduced_density_matrix(np.kron(b, a), [0])  # qubit 0 is the rightmost factor
    assert np.allclose(rho, np.outer(a, a.conj()), atol=ATOL)


# --- Validation ----------------------------------------------------------------------------


def test_rejects_unnormalised_state():
    with pytest.raises(ValueError):
        entanglement_entropy(np.array([1.0, 0, 0, 1.0]), [0])


@pytest.mark.parametrize("subset", [[], [0, 0], [2]])
def test_rejects_invalid_subsystems(subset):
    with pytest.raises(ValueError):
        schmidt_coefficients(bell_circuit().run(), subset)
