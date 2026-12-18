# Design decisions

Each entry records the context, the decision and its consequences.

## D-001 — Own NumPy simulator; Qiskit only for verification
*2026-12-18*

**Context.** The project aims to demonstrate understanding of the underlying linear algebra,
not just the use of a framework.

**Decision.** Implement a state-vector simulator from scratch in NumPy. Qiskit is an optional
extra (`.[qiskit]`) used exclusively in tests to cross-check results.

**Consequences.** More code to write and test. The core package has no dependency on Qiskit,
and the Qiskit tests are skipped when it is not installed.

## D-002 — Little-endian qubit ordering
*2026-12-18*

**Context.** A basis state `|q_{n-1} … q_1 q_0⟩` must map to an index in the state vector.
Textbooks often use big-endian ordering; Qiskit uses little-endian.

**Decision.** Qubit 0 is the least significant bit: index `i = Σ_k q_k · 2^k`.

**Consequences.** Results compare directly with Qiskit. Because NumPy's C-order reshape puts
the most significant bit on axis 0, qubit `k` corresponds to tensor axis `n − 1 − k`.

## D-003 — `src/` layout, hatchling, package name `qecon`
*2026-12-18*

**Context.** Tests must run against the installed package, not the working directory.

**Decision.** Use a `src/` layout built with hatchling. The distribution is named
`quantum-for-economists` and the import package is `qecon` (free on PyPI as of 2026-12-18).
The version is defined once, in `src/qecon/__init__.py`.

**Consequences.** It needs an editable install (`pip install -e .`) for development.

## D-004 — Supported Python versions
*2026-12-18*

**Context.** The code uses modern typing syntax and should run on current interpreters.

**Decision.** Require Python ≥ 3.11 and test 3.11–3.14 in CI.

**Consequences.** Older interpreters are not supported.

## D-005 — Gates applied by tensor contraction, never as 2ⁿ × 2ⁿ matrices
*2026-12-18*

**Context.** Applying a single-qubit gate as `I ⊗ … ⊗ U ⊗ … ⊗ I` costs O(4ⁿ) memory and time.

**Decision.** Reshape the state into a tensor of shape `(2,) * n`, contract the gate with the
qubit's axis (`np.tensordot`) and move the axis back. A brute-force Kronecker implementation
lives in `tests/_reference.py` and is used only to check the simulator for n ≤ 5.

**Consequences.** O(2ⁿ) per single-qubit gate. Correctness rests on the axis mapping
`axis = n − 1 − qubit` (D-002), which the tests check against the reference for every qubit.

## D-006 — Numerical and API conventions
*2026-12-18*

**Context.** A small numerical library needs predictable types and no hidden side effects.

**Decision.**
- States and gates are `complex128` NumPy arrays.
- Simulator functions are pure: they return a new array and never modify their inputs.
- Fixed gates (`I, X, Y, Z, H, S, T`) are read-only module constants.
- Rotations use `R_P(θ) = exp(−iθP/2)`, the same convention as Qiskit, so `R_P(2π) = −I`.
- Basis labels are read as kets (`"011"` = q₂q₁q₀), like Qiskit's `Statevector.from_label`.
- Gate unitarity is not checked at run time (cost); the tests check it instead.
- Floating-point comparisons in tests use `np.allclose(..., atol=1e-12)`.

**Consequences.** Slight extra allocation per gate, in exchange for code that is easy to test.

## D-007 — Basis convention for 4 × 4 gate matrices
*2026-12-18*

**Context.** A two-qubit gate is a 4 × 4 matrix, and one must say which of its two qubits is
the most significant bit of that matrix. Textbooks write `CNOT` with the control first; Qiskit
orders gate matrices little-endian in their arguments, so its `CXGate` matrix looks different.

**Decision.** `apply_2q(state, gate, a, b)` reads `gate` in the basis `|a b⟩`: the first
argument is the most significant bit of the 4 × 4 matrix. `CNOT`, `CZ` and `controlled(U)` are
written in the textbook form with the control first, so `apply_2q(state, CNOT, control, target)`.
This is independent of how the *state vector* is ordered (D-002).

**Consequences.** Gate matrices match the textbook and `np.kron(A, B)` on `(a, b)` equals `A` on
`a` followed by `B` on `b` (tested). Comparisons with Qiskit must be done on states, not on raw
gate matrices.

## D-008 — Circuit API: mutable builder of immutable operations
*2026-12-18*

**Context.** Later phases (amplitude estimation, QAOA) need to build, reverse and combine
circuits, and the Qiskit cross-check needs to translate them gate by gate.

**Decision.**
- `Circuit(n)` is a mutable builder with a fluent interface (`Circuit(2).h(0).cx(0, 1)`).
- Each gate is stored as a frozen `Operation(name, qubits, matrix, params)`. Matrices are copied
  and made read-only, so later changes to a caller's array cannot alter a circuit.
- Gate names follow Qiskit (`h`, `cx`, `rz`, `sdg` ...) to make translation trivial.
- `inverse()` reverses the order and conjugate-transposes each matrix; `compose()` and `copy()`
  return new circuits. `to_matrix()` builds the full unitary and is meant for tests only.
- Only one- and two-qubit gates. Gates on more qubits will be decomposed when needed.

**Consequences.** Running a circuit is a plain loop over `apply_1q` / `apply_2q`, so its
correctness reduces to phases 1–2. Storing matrices costs a little memory per gate, which is
irrelevant at the sizes this project simulates.

## D-009 — Measurement: explicit RNG, little-endian outcomes, no hidden state
*2026-12-18*

**Context.** Convergence plots must be reproducible, and measured bit strings must mean the same
thing here and in Qiskit.

**Decision.**
- Every random function takes `rng` as a `numpy.random.Generator`, an integer seed or `None`.
  There is no global random state.
- When a subset `qubits` is measured, `qubits[0]` is the least significant bit of the outcome
  index; bit strings are written as kets (`qubits[-1]` first). This matches Qiskit's
  `Statevector.probabilities(qargs)` and counts.
- Measurement does not mutate a state: `collapse` / `measure_qubit` return the
  post-measurement state. Sampling refuses states whose norm differs from 1 by more than 1e-9.
- Pauli-string labels are read like kets (rightmost character = qubit 0), as Qiskit's `Pauli`.
- Statistical tests use a fixed seed and a 5σ tolerance, so they are deterministic and still
  meaningful.

**Consequences.** Results are bit-for-bit reproducible given a seed. Sampling uses
`Generator.choice`, so sequences differ from Qiskit's samplers; cross-checks compare
probabilities, not samples.

## D-010 — Entanglement via the Schmidt decomposition (SVD), pure states only
*2026-12-18*

**Context.** We need a quantitative test that a state is entangled, not just a visual one.

**Decision.** For a bipartition `A | B` the state is reshaped into a `2^|A| × 2^|B|` matrix `M`.
Its singular values are the Schmidt coefficients; the entropy of entanglement is the Shannon
entropy (base 2 by default) of their squares, and `ρ_A = M M†`. Only pure states are handled:
the simulator never produces mixed states, so no density-matrix simulator is needed.
Bell states are prepared exactly, without global phase (`ψ⁻` uses a final `Z`).

**Consequences.** One SVD per query, `O(min(2^|A|, 2^|B|)·2^n)`. The tests check the defining
properties: product states have rank 1, Bell and GHZ cuts give exactly 1 bit, entropy is
symmetric, bounded by `min(|A|, |B|)` and invariant under local unitaries, and `diag(ρ_A)`
equals the marginal measurement probabilities.

## D-011 — Cross-validation against Qiskit
*2026-12-18*

**Context.** Analytic tests and brute-force references are written by the same author as the
simulator, so they can share a misconception. An independent implementation catches that.

**Decision.** `tests/test_qiskit.py` translates circuits gate by gate into Qiskit (the
translator lives in the tests, never in `qecon`) and compares, with tolerance 1e-10:
240 random circuits of 30 gates on 1–6 qubits (including random 1- and 2-qubit unitaries),
inverses, Bell and GHZ states, marginal probabilities, Pauli expectation values, reduced
density matrices and entanglement entropies. Because both use `R_P(θ) = exp(−iθP/2)`, states
are compared exactly, global phase included. A dedicated CI job installs `.[qiskit]` and fails
if Qiskit cannot be imported, so these tests cannot be skipped silently there.

**Consequences.** A 4 × 4 matrix on `(a, b)` is passed to Qiskit as `unitary(M, [b, a])`
(D-007); a test with a non-symmetric gate guards that translation. Verified locally with
Qiskit 2.6.3.

## D-012 — Notebooks: short, executed, reproducible
*2026-12-18*

**Context.** Notebooks are the showcase of each module, and the README quotes their results.

**Decision.** Each notebook has a brief explanation per section (not a long tutorial), uses only
`qecon`, fixes every random seed and saves its figures to `docs/figures/`. Notebooks are stored
*with* outputs so they render on GitHub, and a CI job runs them top to bottom with `nbmake`
(added to the `dev` extra together with `ipykernel`). Ruff lints and formats notebook cells too.

**Consequences.** The numbers in the README can be regenerated exactly by running the notebook.
Theory curves are labelled as asymptotic where they are (e.g. the normal approximation for the
mean absolute sampling error).
