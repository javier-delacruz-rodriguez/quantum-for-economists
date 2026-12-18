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
