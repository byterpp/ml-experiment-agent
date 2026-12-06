"""Loading training runs from disk.

Expected layout (one folder per run):

    runs/
      baseline_lr1e-3/
        config.json     # hyperparameters (any flat JSON object)
        metrics.csv     # one row per epoch, must contain an `epoch` column
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


class RunNotFoundError(KeyError):
    """Raised when a run name does not exist in the store."""


@dataclass
class Run:
    name: str
    config: dict
    metrics: pd.DataFrame
    path: Path = field(repr=False)

    @property
    def metric_names(self) -> list[str]:
        return [c for c in self.metrics.columns if c != "epoch"]


class RunStore:
    """Read-only access to a directory of training runs."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Runs directory not found: {self.root}")
        self._cache: dict[str, Run] = {}

    def names(self) -> list[str]:
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and (p / "metrics.csv").exists()
        )

    def get(self, name: str) -> Run:
        if name in self._cache:
            return self._cache[name]
        path = self.root / name
        # Guard against path traversal: the model controls `name`.
        if path.resolve().parent != self.root.resolve() or not (path / "metrics.csv").exists():
            raise RunNotFoundError(
                f"Unknown run '{name}'. Available runs: {', '.join(self.names())}"
            )
        config_file = path / "config.json"
        config = json.loads(config_file.read_text()) if config_file.exists() else {}
        metrics = pd.read_csv(path / "metrics.csv")
        if "epoch" not in metrics.columns:
            raise ValueError(f"metrics.csv in run '{name}' has no 'epoch' column")
        run = Run(name=name, config=config, metrics=metrics.sort_values("epoch"), path=path)
        self._cache[name] = run
        return run

    def all(self) -> list[Run]:
        return [self.get(n) for n in self.names()]
