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

- [ ] Fundamentals: states, gates, measurement, entanglement
- [ ] Application 1: European option pricing (Black–Scholes, Monte Carlo, amplitude estimation)
- [ ] Application 2: Portfolio selection as a QUBO (QAOA / VQE)
- [ ] Limits of quantum computing in finance

## Installation

Requires Python 3.11+.

```bash
git clone <repo-url>
cd quantum-for-economists
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Optional cross-validation against Qiskit:

```bash
pip install -e ".[dev,qiskit]"
```

## License

MIT © Javier de la Cruz
