"""Generate synthetic training runs with known behaviours (used by tests, evals and the demo).

    python scripts/make_sample_runs.py examples/runs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EPOCHS = 20


def _curve(start: float, end: float, speed: float, n: int = EPOCHS) -> np.ndarray:
    t = np.arange(1, n + 1)
    return end + (start - end) * np.exp(-speed * t)


def make_runs(root: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    noise = lambda scale: rng.normal(0, scale, EPOCHS)
    epochs = np.arange(1, EPOCHS + 1)

    runs: dict[str, tuple[dict, dict]] = {}

    # Healthy baseline.
    tl = _curve(1.2, 0.30, 0.25) + noise(0.01)
    vl = _curve(1.2, 0.42, 0.22) + noise(0.01)
    va = 0.865 - 0.5 * np.exp(-0.25 * epochs) + noise(0.003)
    runs["baseline_lr1e-3"] = ({"lr": 1e-3, "dropout": 0.1, "batch_size": 32, "optimizer": "adam"},
                               {"train_loss": tl, "val_loss": vl, "val_acc": va})

    # Best run: dropout helps.
    tl = _curve(1.2, 0.33, 0.25) + noise(0.01)
    vl = _curve(1.2, 0.34, 0.24) + noise(0.008)
    va = 0.892 - 0.5 * np.exp(-0.25 * epochs) + noise(0.003)
    runs["dropout0.3_lr1e-3"] = ({"lr": 1e-3, "dropout": 0.3, "batch_size": 32, "optimizer": "adam"},
                                 {"train_loss": tl, "val_loss": vl, "val_acc": va})

    # Overfitting: val_loss bottoms out at epoch 7 and climbs while train_loss keeps falling.
    tl = _curve(1.2, 0.02, 0.30) + noise(0.005)
    vl = np.where(epochs <= 7, _curve(1.2, 0.45, 0.35), 0.50 + 0.035 * (epochs - 7)) + noise(0.005)
    va = np.where(epochs <= 7, 0.845 - 0.5 * np.exp(-0.35 * epochs), 0.84 - 0.004 * (epochs - 7)) + noise(0.002)
    runs["no_dropout_lr1e-3"] = ({"lr": 1e-3, "dropout": 0.0, "batch_size": 32, "optimizer": "adam"},
                                 {"train_loss": tl, "val_loss": vl, "val_acc": va})

    # Divergence: learning rate too high, loss explodes then NaN.
    tl = np.concatenate([[1.2, 0.95, 1.4, 3.8, 12.5], [np.nan] * (EPOCHS - 5)])
    vl = np.concatenate([[1.25, 1.05, 1.9, 6.2, 25.0], [np.nan] * (EPOCHS - 5)])
    va = np.concatenate([[0.40, 0.48, 0.31, 0.12, 0.10], [np.nan] * (EPOCHS - 5)])
    runs["high_lr1e-1"] = ({"lr": 1e-1, "dropout": 0.1, "batch_size": 32, "optimizer": "sgd"},
                           {"train_loss": tl, "val_loss": vl, "val_acc": va})

    # Plateau: learning rate too small, barely learns.
    tl = _curve(1.2, 0.98, 0.5) + noise(0.002)
    vl = _curve(1.22, 1.00, 0.5) + noise(0.002)
    va = 0.62 - 0.2 * np.exp(-0.5 * epochs) + noise(0.0005)
    runs["small_lr1e-5"] = ({"lr": 1e-5, "dropout": 0.1, "batch_size": 32, "optimizer": "adam"},
                            {"train_loss": tl, "val_loss": vl, "val_acc": va})

    for name, (config, metrics) in runs.items():
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(config, indent=2))
        df = pd.DataFrame({"epoch": epochs, **{k: np.round(v, 4) for k, v in metrics.items()}})
        df.to_csv(d / "metrics.csv", index=False)


if __name__ == "__main__":
    make_runs(Path(sys.argv[1] if len(sys.argv) > 1 else "examples/runs"))
