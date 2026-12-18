from functools import reduce

import numpy as np
import pytest

from _reference import random_state
from qecon import gates
from qecon.circuit import Circuit
from qecon.measurement import (
    collapse,
    counts,
    expectation,
    expectation_diagonal,
    measure_qubit,
    probabilities,
    sample,
)
from qecon.states import basis_state, zero_state

ATOL = 1e-12
PAULI = {"I": gates.I, "X": gates.X, "Y": gates.Y, "Z": gates.Z}
BELL = Circuit(2).h(0).cx(0, 1).run()


def brute_force_marginal(state, qubits):
    """Marginal probabilities by looping over basis states (independent of the reshape trick)."""
    p = np.abs(state) ** 2
    out = np.zeros(2 ** len(qubits))
    for index, prob in enumerate(p):
        j = sum(((index >> q) & 1) << i for i, q in enumerate(qubits))
        out[j] += prob
    return out


# --- Born rule -----------------------------------------------------------------------------


@pytest.mark.parametrize("label", ["0", "1", "01", "110"])
def test_basis_states_are_deterministic(label):
    p = probabilities(basis_state(label))
    assert p[int(label, 2)] == 1
    assert p.sum() == 1


def test_plus_state_is_fifty_fifty():
    assert np.allclose(probabilities(Circuit(1).h(0).run()), [0.5, 0.5], atol=ATOL)


def test_ry_gives_cos_sin_squared():
    theta = 0.8
    p = probabilities(Circuit(1).ry(theta, 0).run())
    assert np.allclose(p, [np.cos(theta / 2) ** 2, np.sin(theta / 2) ** 2], atol=ATOL)


def test_probabilities_are_real_and_sum_to_one():
    p = probabilities(random_state(4, np.random.default_rng(0)))
    assert p.dtype == np.float64
    assert np.isclose(p.sum(), 1.0, atol=ATOL)
    assert np.all(p >= 0)


@pytest.mark.parametrize(
    "qubits", [(0,), (2,), (0, 1), (1, 0), (3, 1), (0, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1)]
)
def test_marginals_match_brute_force(qubits):
    state = random_state(4, np.random.default_rng(1))
    assert np.allclose(probabilities(state, qubits), brute_force_marginal(state, qubits), atol=ATOL)


def test_marginal_of_bell_state_is_uniform():
    assert np.allclose(probabilities(BELL, [0]), [0.5, 0.5], atol=ATOL)
    assert np.allclose(probabilities(BELL, [1]), [0.5, 0.5], atol=ATOL)


def test_marginal_outcome_order_follows_qubit_list():
    state = basis_state("001")  # q0 = 1
    assert probabilities(state, [0, 2])[0b01] == 1  # bit 0 of the outcome is q0
    assert probabilities(state, [2, 0])[0b10] == 1  # bit 1 of the outcome is q0


# --- Sampling ------------------------------------------------------------------------------


def test_sampling_is_reproducible_with_seed():
    state = random_state(3, np.random.default_rng(2))
    assert np.array_equal(sample(state, 500, rng=42), sample(state, 500, rng=42))
    assert counts(state, 500, rng=np.random.default_rng(7)) == counts(state, 500, rng=7)


def test_sample_frequencies_match_born_rule():
    state = random_state(3, np.random.default_rng(3))
    shots = 200_000
    p = probabilities(state)
    freq = np.bincount(sample(state, shots, rng=2026), minlength=p.size) / shots
    sigma = np.sqrt(p * (1 - p) / shots)
    assert np.all(np.abs(freq - p) < 5 * sigma + 1e-12)


def test_counts_of_bell_state_only_contain_correlated_outcomes():
    result = counts(BELL, 10_000, rng=0)
    assert set(result) == {"00", "11"}
    assert sum(result.values()) == 10_000


def test_counts_use_ket_order_for_subsets():
    state = basis_state("001")
    assert counts(state, 10, rng=0, qubits=[0, 2]) == {"01": 10}
    assert counts(state, 10, rng=0, qubits=[2, 0]) == {"10": 10}


def test_sampling_rejects_unnormalised_state():
    with pytest.raises(ValueError):
        sample(np.array([1.0, 1.0]), 10, rng=0)


@pytest.mark.parametrize("shots", [0, -5])
def test_sampling_rejects_non_positive_shots(shots):
    with pytest.raises(ValueError):
        sample(zero_state(1), shots, rng=0)


@pytest.mark.parametrize("qubits", [[], [0, 0], [3]])
def test_rejects_invalid_qubit_lists(qubits):
    with pytest.raises(ValueError):
        probabilities(zero_state(3), qubits)


# --- Collapse ------------------------------------------------------------------------------


@pytest.mark.parametrize("outcome", [0, 1])
def test_measuring_one_bell_qubit_fixes_the_other(outcome):
    prob, post = collapse(BELL, 0, outcome)
    assert np.isclose(prob, 0.5, atol=ATOL)
    label = "11" if outcome else "00"
    assert np.allclose(post, basis_state(label), atol=ATOL)


def test_collapse_probability_matches_marginal_and_post_state_is_normalised():
    state = random_state(4, np.random.default_rng(4))
    for qubit in range(4):
        marginal = probabilities(state, [qubit])
        for outcome in (0, 1):
            prob, post = collapse(state, qubit, outcome)
            assert np.isclose(prob, marginal[outcome], atol=ATOL)
            assert np.isclose(np.linalg.norm(post), 1.0, atol=ATOL)
            assert np.isclose(probabilities(post, [qubit])[outcome], 1.0, atol=ATOL)


def test_collapse_leaves_unmeasured_qubits_in_their_conditional_state():
    # |psi> = |+> ⊗ |1>  (q1 = +, q0 = 1). Measuring q0 must leave q1 in |+>.
    state = Circuit(2).x(0).h(1).run()
    _, post = collapse(state, 0, 1)
    assert np.allclose(post, state, atol=ATOL)


def test_collapse_rejects_impossible_outcome():
    with pytest.raises(ValueError):
        collapse(basis_state("0"), 0, 1)


@pytest.mark.parametrize("outcome", [2, -1])
def test_collapse_rejects_invalid_outcome(outcome):
    with pytest.raises(ValueError):
        collapse(BELL, 0, outcome)


def test_measure_qubit_is_reproducible_and_consistent():
    outcome, post = measure_qubit(BELL, 1, rng=123)
    assert measure_qubit(BELL, 1, rng=123)[0] == outcome
    assert np.allclose(post, basis_state("11" if outcome else "00"), atol=ATOL)


def test_measure_qubit_statistics():
    state = Circuit(1).ry(1.1, 0).run()
    p_one = probabilities(state)[1]
    rng = np.random.default_rng(9)
    ones = sum(measure_qubit(state, 0, rng)[0] for _ in range(20_000))
    sigma = np.sqrt(p_one * (1 - p_one) / 20_000)
    assert abs(ones / 20_000 - p_one) < 5 * sigma


def test_input_state_is_not_modified():
    state = random_state(3, np.random.default_rng(6))
    original = state.copy()
    collapse(state, 1, 0)
    measure_qubit(state, 2, rng=0)
    sample(state, 10, rng=0)
    assert np.array_equal(state, original)


# --- Expectation values --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("circuit", "pauli", "value"),
    [
        (Circuit(1), "Z", 1.0),
        (Circuit(1).x(0), "Z", -1.0),
        (Circuit(1).h(0), "Z", 0.0),
        (Circuit(1).h(0), "X", 1.0),
        (Circuit(1).h(0).s(0), "Y", 1.0),
        (Circuit(2).h(0).cx(0, 1), "ZZ", 1.0),
        (Circuit(2).h(0).cx(0, 1), "XX", 1.0),
        (Circuit(2).h(0).cx(0, 1), "YY", -1.0),
        (Circuit(2).h(0).cx(0, 1), "ZI", 0.0),
        (Circuit(2).x(0), "IZ", -1.0),
        (Circuit(2).x(0), "ZI", 1.0),
    ],
)
def test_known_expectation_values(circuit, pauli, value):
    assert np.isclose(expectation(circuit.run(), pauli), value, atol=ATOL)


@pytest.mark.parametrize("pauli", ["XYZ", "ZZI", "IYI", "XXX", "III", "YZX"])
def test_expectation_matches_brute_force(pauli):
    state = random_state(3, np.random.default_rng(8))
    operator = reduce(np.kron, [PAULI[c] for c in pauli])  # leftmost factor = qubit n-1
    expected = np.vdot(state, operator @ state)
    assert np.isclose(expectation(state, pauli), expected.real, atol=ATOL)
    assert abs(expected.imag) < ATOL


def test_z_expectation_equals_probability_difference():
    state = random_state(3, np.random.default_rng(10))
    p = probabilities(state, [1])
    assert np.isclose(expectation(state, "IZI"), p[0] - p[1], atol=ATOL)


def test_diagonal_expectation():
    state = random_state(2, np.random.default_rng(11))
    values = np.array([3.0, -1.0, 0.5, 2.0])
    assert np.isclose(expectation_diagonal(state, values), probabilities(state) @ values, atol=ATOL)
    # diag(1, -1, 1, -1) is Z on qubit 0
    assert np.isclose(expectation_diagonal(state, [1, -1, 1, -1]), expectation(state, "IZ"))


@pytest.mark.parametrize("pauli", ["Z", "ZZZ", "ZA", 3])
def test_expectation_rejects_invalid_pauli_strings(pauli):
    with pytest.raises(ValueError):
        expectation(zero_state(2), pauli)


def test_diagonal_expectation_rejects_wrong_length():
    with pytest.raises(ValueError):
        expectation_diagonal(zero_state(2), [1, 2, 3])
