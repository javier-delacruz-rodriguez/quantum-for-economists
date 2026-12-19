# quantum-for-economists

> **Resumen (ES).** Introducción a la computación cuántica orientada a economía y finanzas.
> Incluye un simulador de vector de estado escrito desde cero en NumPy, verificado con tests
> analíticos y contra Qiskit, y aplicaciones como la valoración de opciones por estimación de
> amplitud cuántica. Es una simulación clásica con fines didácticos: no se afirma ventaja
> cuántica práctica.

A from-scratch NumPy state-vector simulator and a small set of quantum algorithms applied to
economics and finance. Qiskit is used only as an optional dependency to cross-check results.

## Status

Work in progress.

- [x] Fundamentals: states, gates, measurement, entanglement
- [ ] Application 1: European option pricing (Black–Scholes, Monte Carlo, amplitude estimation)
- [ ] Application 2: Portfolio selection as a QUBO (QAOA / VQE)
- [ ] Limits of quantum computing in finance

## Fundamentals

The package `qecon` is a state-vector simulator written from scratch in NumPy:

```python
from qecon import Circuit, counts, entanglement_entropy

bell = Circuit(2).h(0).cx(0, 1)  # (|00> + |11>)/√2
state = bell.run()
counts(state, shots=1000, rng=2026)  # {'00': 464, '11': 536}
entanglement_entropy(state, subsystem=[0])  # 1.0 bit
```

| Module | Contents |
|---|---|
| `states` | `zero_state`, `basis_state` (little-endian, ket labels as in Qiskit) |
| `gates` | `I X Y Z H S T`, `rx ry rz`, `CNOT CZ SWAP`, `controlled(U)` |
| `simulator` | `apply_1q`, `apply_2q`: gates applied by reshape + `tensordot`, O(2ⁿ) per gate, never building 2ⁿ × 2ⁿ matrices |
| `circuit` | `Circuit` builder with `run`, `inverse`, `compose`, `to_matrix` |
| `measurement` | Born-rule probabilities and marginals, seeded sampling, collapse, Pauli and diagonal expectation values |
| `entanglement` | Bell and GHZ circuits, Schmidt coefficients, entanglement entropy, reduced density matrices |

The notebook [`notebooks/01_fundamentals.ipynb`](notebooks/01_fundamentals.ipynb) produces the
figure and tables below (fixed seeds, so they are reproducible):

![Measurement statistics and sampling error](docs/figures/fundamentals.png)

Entanglement entropy across a cut `A | rest`:

| State | Subsystem A | S(A) [bits] |
|---|---|---|
| \|+⟩\|0⟩ (product) | {q0} | 0.0000 |
| Bell Φ⁺ | {q0} | 1.0000 |
| GHZ, 4 qubits | {q0} | 1.0000 |
| GHZ, 4 qubits | {q0, q1} | 1.0000 |
| Random, 4 qubits | {q0} | 0.7862 |
| Random, 4 qubits | {q0, q1} | 1.2330 |

Error of a probability (p = 0.3) estimated from N shots, mean over 200 runs. The fitted
log-log slope is −0.501; the theoretical rate is −1/2, the same as classical Monte Carlo:

| Shots N | Mean \|p̂ − p\| | √(2/π)·√(p(1−p)/N) |
|---:|---:|---:|
| 10 | 0.11550 | 0.11562 |
| 100 | 0.03980 | 0.03656 |
| 1 000 | 0.01165 | 0.01156 |
| 10 000 | 0.00361 | 0.00366 |
| 100 000 | 0.00114 | 0.00116 |

### How it is verified

| Check | What it compares |
|---|---|
| Analytic identities | `HH = I`, `S² = Z`, `XY = iZ`, `R_P(2π) = −I`, CNOT truth tables, `SWAP = 3·CNOT` … |
| Brute-force references | `apply_1q` vs explicit Kronecker products and `apply_2q` vs an entry-by-entry operator, for every qubit (pair) with n ≤ 5 |
| Statistical tests | Sampling frequencies within 5σ of the Born rule, with fixed seeds |
| Entanglement properties | Product states have Schmidt rank 1; Bell/GHZ give 1 bit on every cut; entropy is symmetric, bounded and invariant under local unitaries |
| Qiskit (optional) | 240 random circuits on 1–6 qubits, inverses, marginals, Pauli expectations, reduced density matrices and entropies agree to 1e-10 |

This is a classical simulation: memory grows as 2ⁿ, so it is a tool for learning and for
checking small algorithms, not a source of speed-up. Design decisions are recorded in
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## Installation

Requires Python 3.11+.

```bash
git clone https://github.com/javier-delacruz-rodriguez/quantum-for-economists.git
cd quantum-for-economists
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Optional cross-validation against Qiskit:

```bash
pip install -e ".[dev,qiskit]"
pytest
```

Run the notebooks from top to bottom (as the CI does):

```bash
pytest --nbmake notebooks
```

## License

MIT © Javier de la Cruz
