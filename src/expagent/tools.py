"""Tools the agent can call. Each tool is a plain Python function plus a JSON schema.

Tools return JSON-serialisable dicts. Errors are raised as exceptions and turned
into `is_error` tool results by the agent loop, so the model can recover.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .runs import Run, RunStore


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


def metric_direction(metric: str) -> str:
    """Lower is better for losses and errors, higher for everything else."""
    m = metric.lower()
    return "min" if any(k in m for k in ("loss", "err", "wer", "mse", "mae")) else "max"


def _clean(x: Any) -> Any:
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 5)
    if hasattr(x, "item"):  # numpy scalar
        return _clean(x.item())
    return x


def _require_metric(run: Run, metric: str) -> None:
    if metric not in run.metrics.columns:
        raise ValueError(
            f"Run '{run.name}' has no metric '{metric}'. Available: {', '.join(run.metric_names)}"
        )


def _best(run: Run, metric: str) -> tuple[int, float]:
    _require_metric(run, metric)
    series = run.metrics.set_index("epoch")[metric].dropna()
    if series.empty:
        raise ValueError(f"Metric '{metric}' in run '{run.name}' has no valid values")
    epoch = series.idxmin() if metric_direction(metric) == "min" else series.idxmax()
    return int(epoch), float(series[epoch])


# ---------------------------------------------------------------- tool functions


def list_runs(store: RunStore) -> dict:
    return {
        "runs": [
            {"name": r.name, "epochs": int(r.metrics["epoch"].max()), "metrics": r.metric_names, "config": r.config}
            for r in store.all()
        ]
    }


def get_run_summary(store: RunStore, run: str) -> dict:
    r = store.get(run)
    last = r.metrics.iloc[-1]
    summary: dict[str, Any] = {"name": r.name, "config": r.config, "epochs": int(last["epoch"]), "final": {}, "best": {}}
    for m in r.metric_names:
        summary["final"][m] = _clean(last[m])
        try:
            epoch, value = _best(r, m)
            summary["best"][m] = {"epoch": epoch, "value": _clean(value), "direction": metric_direction(m)}
        except ValueError:
            summary["best"][m] = None
    return summary


def compare_runs(store: RunStore, metric: str, runs: list[str] | None = None) -> dict:
    selected = [store.get(n) for n in runs] if runs else store.all()
    rows, skipped = [], []
    for r in selected:
        try:
            epoch, value = _best(r, metric)
            rows.append({"run": r.name, "best_value": _clean(value), "best_epoch": epoch})
        except ValueError as e:
            skipped.append({"run": r.name, "reason": str(e)})
    reverse = metric_direction(metric) == "max"
    rows.sort(key=lambda row: row["best_value"], reverse=reverse)
    return {"metric": metric, "direction": metric_direction(metric), "ranking": rows, "skipped": skipped}


def detect_issues(store: RunStore, run: str, patience: int = 3) -> dict:
    """Heuristic training diagnostics: divergence, overfitting, plateau."""
    r = store.get(run)
    df = r.metrics
    issues: list[dict] = []

    # 1. Divergence: NaN/inf or loss exploding to >3x its minimum.
    for col in [c for c in r.metric_names if "loss" in c.lower()]:
        s = df[col]
        bad = s.isna() | ~s.apply(lambda v: math.isfinite(v) if isinstance(v, (int, float)) else False)
        if bad.any():
            issues.append({"type": "divergence", "metric": col,
                           "detail": f"{col} became NaN/inf at epoch {int(df.loc[bad, 'epoch'].iloc[0])}"})
        elif len(s) > 1 and s.iloc[-1] > 3 * s.min():
            issues.append({"type": "divergence", "metric": col,
                           "detail": f"{col} ended at {s.iloc[-1]:.4g}, >3x its minimum {s.min():.4g}"})

    # 2. Overfitting: val_loss rising for `patience` epochs after its best while train_loss keeps falling.
    if {"train_loss", "val_loss"} <= set(df.columns):
        best_epoch, _ = _best(r, "val_loss")
        after = df[df["epoch"] > best_epoch]
        if len(after) >= patience and after["train_loss"].iloc[-1] < df.loc[df["epoch"] == best_epoch, "train_loss"].iloc[0]:
            gap = after["val_loss"].iloc[-1] - after["train_loss"].iloc[-1]
            issues.append({"type": "overfitting", "metric": "val_loss",
                           "detail": f"val_loss best at epoch {best_epoch}, then worse for {len(after)} epochs "
                                     f"while train_loss kept dropping (final gap {gap:.4g}). Consider early stopping "
                                     f"at epoch {best_epoch} or more regularisation."})

    # 3. Underfitting: training loss barely moved, so the model is not learning (e.g. LR too small).
    if "train_loss" in df.columns and not any(i["type"] == "divergence" for i in issues):
        s = df["train_loss"].dropna()
        if len(s) > patience and s.iloc[-1] > 0.7 * s.iloc[0]:
            drop = 1 - s.iloc[-1] / s.iloc[0]
            issues.append({"type": "underfitting", "metric": "train_loss",
                           "detail": f"train_loss fell only {drop:.0%} over {len(s)} epochs "
                                     f"({s.iloc[0]:.4g} -> {s.iloc[-1]:.4g}); the model is barely learning. "
                                     f"Check the learning rate or model capacity."})

    # 4. Plateau (informational): validation metrics stopped changing, i.e. more epochs won't help.
    notes: list[dict] = []
    for col in [c for c in r.metric_names if c.startswith("val_")]:
        s = df[col].dropna()
        if len(s) > patience * 2:
            window = s.iloc[-(patience + 1):]
            rel = abs(window.iloc[-1] - window.iloc[0]) / (abs(window.iloc[0]) + 1e-12)
            if rel < 0.005:
                notes.append({"type": "plateau", "metric": col,
                              "detail": f"{col} changed by only {rel:.2%} over the last {patience} epochs "
                                        f"(converged; more epochs are unlikely to help)"})

    return {"run": r.name, "healthy": not issues, "issues": issues, "notes": notes}


def plot_metric(store: RunStore, metric: str, runs: list[str] | None = None, out_dir: str = "plots") -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [store.get(n) for n in runs] if runs else store.all()
    fig, ax = plt.subplots(figsize=(7, 4))
    plotted = []
    for r in selected:
        if metric in r.metrics.columns:
            ax.plot(r.metrics["epoch"], r.metrics[metric], label=r.name)
            plotted.append(r.name)
    if not plotted:
        plt.close(fig)
        raise ValueError(f"None of the selected runs has metric '{metric}'")
    if metric_direction(metric) == "min":
        ax.set_yscale("log")  # one diverging run would otherwise flatten every other curve
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric + (" (log scale)" if metric_direction(metric) == "min" else ""))
    ax.set_title(metric)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"{metric}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return {"saved_to": str(path), "runs": plotted}


# ---------------------------------------------------------------- registry

_RUN_LIST = {"type": "array", "items": {"type": "string"}, "description": "Run names. Omit to use all runs."}


def build_tools(store: RunStore, plot_dir: str = "plots") -> dict[str, Tool]:
    tools = [
        Tool("list_runs", "List all training runs with their hyperparameters, number of epochs and logged metrics. "
             "Call this first if you don't know the run or metric names.",
             {"type": "object", "properties": {}}, lambda: list_runs(store)),
        Tool("get_run_summary", "Config, final values and best epoch/value of every metric for one run.",
             {"type": "object", "properties": {"run": {"type": "string"}}, "required": ["run"]},
             lambda run: get_run_summary(store, run)),
        Tool("compare_runs", "Rank runs by the best value of a metric (direction inferred: losses lower-is-better).",
             {"type": "object", "properties": {"metric": {"type": "string"}, "runs": _RUN_LIST}, "required": ["metric"]},
             lambda metric, runs=None: compare_runs(store, metric, runs)),
        Tool("detect_issues", "Diagnose a run for divergence, overfitting and plateaus.",
             {"type": "object", "properties": {"run": {"type": "string"},
                                               "patience": {"type": "integer", "minimum": 1, "default": 3}},
              "required": ["run"]},
             lambda run, patience=3: detect_issues(store, run, patience)),
        Tool("plot_metric", "Plot a metric over epochs for several runs and save a PNG. Returns the file path.",
             {"type": "object", "properties": {"metric": {"type": "string"}, "runs": _RUN_LIST}, "required": ["metric"]},
             lambda metric, runs=None: plot_metric(store, metric, runs, plot_dir)),
    ]
    return {t.name: t for t in tools}
