# chaosx

Chaosx is a compact simulation package for experimenting with chaotic social-behavior dynamics using PCA + bidirectional LSTM modeling.

## Highlights

- Clean Python module with **no import-time side effects**.
- Reproducible simulations via explicit random seed control.
- Config-driven training and perturbation search.
- Runnable CLI for quick local experimentation.
- Lightweight unit tests.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Run a simulation

```bash
python -m chaos.main --time-steps 60 --epochs 20 --seed 42
```

Example output:

```text
Device: cpu
Final training loss: 0.9821
Perturbations tried: 8
Pivotal states found: 13
```

## Run tests

```bash
pytest -q
```

## Project structure

- `chaos/main.py`: core model, training, perturbation search, CLI.
- `chaos/test_main.py`: unit tests for shape, training behavior, perturbation routine, and end-to-end simulation.

