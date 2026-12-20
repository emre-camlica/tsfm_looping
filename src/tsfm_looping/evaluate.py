"""Forecasting and scoring with fev's metric implementations (MASE on the median, WQL on quantiles)."""

from __future__ import annotations

import inspect
import time

import numpy as np
import pandas as pd
import torch
from fev.metrics import MASE, WQL

from .data import EvalTask
from .looping import Plan, looped, plan_cost, plan_fields, plan_label
from .models import get_stack


@torch.inference_mode()
def forecast(pipe, task: EvalTask, batch_size: int = 64) -> np.ndarray:
    """Quantile forecasts [N, H, Q] for the task's quantile levels."""
    kwargs = {}
    if "batch_size" in inspect.signature(pipe.predict).parameters:  # Chronos-Bolt has no batch_size
        kwargs["batch_size"] = batch_size
    quantiles, _ = pipe.predict_quantiles(
        [torch.from_numpy(x) for x in task.past],
        prediction_length=task.horizon,
        quantile_levels=task.quantile_levels,
        **kwargs,
    )
    if isinstance(quantiles, torch.Tensor):  # Chronos-Bolt returns one stacked tensor
        q = quantiles
    else:  # Chronos-2/3 return one (n_variates, H, Q) tensor per series
        q = torch.stack([t.reshape(task.horizon, -1) for t in quantiles])
    return q.float().numpy()


def seasonal_naive(task: EvalTask) -> np.ndarray:
    s, h = task.seasonality, task.horizon
    out = np.empty((task.n_series, h), dtype=np.float32)
    for i, x in enumerate(task.past):
        x = x[~np.isnan(x)] if np.isnan(x).any() else x
        if len(x) == 0:
            out[i] = 0.0
            continue
        last = x[-s:] if len(x) >= s else x[-1:]
        out[i] = np.resize(last, h) if len(x) >= s else np.repeat(x[-1], h)
    return np.repeat(out[..., None], len(task.quantile_levels), axis=-1)


def score(task: EvalTask, q: np.ndarray) -> dict[str, float]:
    levels = task.quantile_levels
    median = q[..., levels.index(0.5)] if 0.5 in levels else np.median(q, axis=-1)
    kwargs = dict(
        y_true=task.future[..., None],
        y_pred=median[..., None],
        y_past=np.concatenate(task.past)[:, None],
        y_past_lengths=np.array([len(x) for x in task.past]),
        q_pred=q[:, :, None, :],
        seasonality=task.seasonality,
        quantile_levels=levels,
    )
    return {"MASE": float(MASE().compute(**kwargs)[0]), "WQL": float(WQL().compute(**kwargs)[0])}


def evaluate_plan(pipe, tasks: list[EvalTask], plan: Plan = None, batch_size: int = 64,
                  injection=None) -> pd.DataFrame:
    n_layers = get_stack(pipe).num_layers
    rows = []
    with looped(pipe, plan, injection=injection if plan is not None else None):
        for task in tasks:
            t0 = time.perf_counter()
            q = forecast(pipe, task, batch_size)
            dt = time.perf_counter() - t0
            rows.append({"task": task.name, **score(task, q), "seconds": dt})
    df = pd.DataFrame(rows)
    df["plan"] = plan_label(plan)
    df["cost"] = plan_cost(plan, n_layers)
    for key, val in plan_fields(plan).items():
        df[key] = val
    return df


def gmean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.mean(np.log(x))))


def summarize(df: pd.DataFrame, reference: pd.DataFrame, metrics=("MASE", "WQL")) -> pd.DataFrame:
    """Geometric mean over tasks of metric / reference metric, per plan (lower is better; 1 = no change)."""
    ref = reference.set_index("task")
    out = []
    for plan, g in df.groupby("plan", sort=False):
        g = g.set_index("task")
        row = {"plan": plan, "cost": g["cost"].iloc[0]}
        for m in metrics:
            ratio = g[m] / ref.loc[g.index, m]
            row[f"{m}_rel"] = gmean(ratio)
            row[f"{m}_wins"] = int((ratio < 1 - 1e-9).sum())
        row["n_tasks"] = len(g)
        out.append(row)
    return pd.DataFrame(out)
