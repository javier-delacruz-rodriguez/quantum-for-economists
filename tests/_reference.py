"""Brute-force reference implementations used only by the tests.

They build full ``2**n x 2**n`` operators with ``np.kron``, which is exponentially more
expensive than the tensor-contraction simulator, but obviously correct for small ``n``.
"""

from __future__ import annotations

from functools import reduce

import numpy as np

_I2 = np.eye(2, dtype=np.complex128)


def full_operator_1q(gate: np.ndarray, qubit: int, n: int) -> np.ndarray:
    """Return ``I ⊗ ... ⊗ gate ⊗ ... ⊗ I`` acting on ``qubit`` (little-endian).

    The leftmost Kronecker factor is qubit ``n - 1``, so ``gate`` sits at position
    ``n - 1 - qubit`` counted from the left.
    """
    factors = [_I2] * n
    factors[n - 1 - qubit] = gate
    return reduce(np.kron, factors)


def full_operator_2q(gate: np.ndarray, qubit_a: int, qubit_b: int, n: int) -> np.ndarray:
    """Return the ``2**n x 2**n`` operator of a 4x4 ``gate`` on ``(qubit_a, qubit_b)``.

    Built entry by entry from the definition (little-endian indices, ``gate`` in the basis
    ``|a b>``), deliberately without Kronecker products or tensor contractions, so that it
    is an independent check of ``apply_2q``.
    """
    dim = 2**n
    op = np.zeros((dim, dim), dtype=np.complex128)
    mask = (1 << qubit_a) | (1 << qubit_b)
    for col in range(dim):
        in_a, in_b = (col >> qubit_a) & 1, (col >> qubit_b) & 1
        rest = col & ~mask
        for out_a in (0, 1):
            for out_b in (0, 1):
                row = rest | (out_a << qubit_a) | (out_b << qubit_b)
                op[row, col] = gate[2 * out_a + out_b, 2 * in_a + in_b]
    return op


def random_state(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a random normalised state on ``n`` qubits."""
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


def random_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Return a random ``dim x dim`` unitary from the QR decomposition of a Gaussian matrix."""
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))
