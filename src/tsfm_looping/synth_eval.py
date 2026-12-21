"""Evaluating models on the synthetic tasks: cached suites, per-series losses, summaries.

Per-series losses of every (model, configuration) are stored as
``data_cache/synthetic_eval/n<N>_s<seed>/<source>/<label>.npz``, so any aggregate and bootstrap
interval can be formed afterwards and finished configurations are not recomputed.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import synthetic as S
from .data import CACHE_DIR
from .evaluate import forecast
from .looping import looped, plan_cost, plan_label

EVAL_ROOT = CACHE_DIR / "synthetic_eval"


def eval_dir(n: int, seed: int) -> Path:
    return EVAL_ROOT / f"n{n}_s{seed}"


def load_tasks(n: int, seed: int) -> list[S.SynthTask]:
    path = CACHE_DIR / "synthetic" / f"suite_n{n}_s{seed}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.perf_counter()
    tasks = S.make_suite(n, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(tasks, f)
    print(f"generated {len(tasks)} tasks in {time.perf_counter() - t0:.0f}s -> {path}", flush=True)
    return tasks


def save_losses(path: Path, losses_by_task: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {f"{t}/{k}": v for t, d in losses_by_task.items() for k, v in d.items()}
    np.savez_compressed(path, **flat)


def load_losses(path: Path) -> dict:
    out: dict = {}
    with np.load(path) as z:
        for key in z.files:
            t, k = key.split("/")
            out.setdefault(t, {})[k] = z[key]
    return out


def unit_path(root: Path, source: str, label: str) -> Path:
    return root / source / f"{label.replace(':', '_').replace(',', '-')}.npz"


def save_references(root: Path, tasks) -> None:
    for name in ("ideal", "linear"):
        path = unit_path(root, "reference", name)
        if not path.exists():
            save_losses(path, {t.name: S.series_losses(t, getattr(t, name)) for t in tasks})


def run_unit(root: Path, pipe, tasks, plan, source: str, batch_size: int, n_layers: int, injection=None) -> None:
    label = plan_label(plan)
    path = unit_path(root, source, label)
    if path.exists():
        return
    t0 = time.perf_counter()
    losses = {}
    with looped(pipe, plan, injection=injection if plan is not None else None):
        for task in tasks:
            q = forecast(pipe, task.to_eval_task(), batch_size)
            losses[task.name] = S.series_losses(task, q.astype(np.float64))
    losses["meta"] = {"cost": np.array(plan_cost(plan, n_layers))}
    save_losses(path, losses)
    print(f"  [{source}] {label:28s} {time.perf_counter() - t0:6.1f}s", flush=True)


def ratio_ci(num, den, boot_idx):
    """Ratio of sums num.sum()/den.sum() with a paired bootstrap interval over series."""
    point = num.sum() / den.sum()
    b = num[boot_idx].sum(1) / den[boot_idx].sum(1)
    return point, *np.percentile(b, [2.5, 97.5])


def summarize(root: Path, tasks, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """One row per (source, configuration, task): WQL relative to the ideal forecast and to the
    source's unlooped configuration, with 95% bootstrap intervals over series."""
    meta = {t.name: (t.family, t.difficulty, t.n_series) for t in tasks}
    n = tasks[0].n_series
    boot_idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    ideal = load_losses(unit_path(root, "reference", "ideal"))
    rows = []
    for src_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for sub in [src_dir] + sorted(p for p in src_dir.iterdir() if p.is_dir()):
            files = sorted(sub.glob("*.npz"))
            if not files:
                continue
            source = sub.relative_to(root).as_posix()
            base = load_losses(sub / "baseline.npz") if (sub / "baseline.npz").exists() else None
            for f in files:
                losses = load_losses(f)
                cost = float(losses.pop("meta", {}).get("cost", 1.0))
                for task, d in losses.items():
                    fam, diff, _ = meta[task]
                    pin, ref = d["pinball"].sum(1), ideal[task]["pinball"].sum(1)
                    row = {"source": source, "plan": f.stem, "cost": cost, "task": task, "family": fam,
                           "difficulty": diff, "WQL": S.wql(d), "MASE": S.mase(d)}
                    row["vs_ideal"], row["vs_ideal_lo"], row["vs_ideal_hi"] = ratio_ci(pin, ref, boot_idx)
                    row["MASE_vs_ideal"] = S.mase(d) / S.mase(ideal[task])
                    for blk in range(S.N_BLOCKS):
                        row[f"vs_ideal_b{blk + 1}"] = d["pinball"][:, blk].sum() / ideal[task]["pinball"][:, blk].sum()
                    if base is not None:
                        row["vs_base"], row["vs_base_lo"], row["vs_base_hi"] = ratio_ci(
                            pin, base[task]["pinball"].sum(1), boot_idx)
                    rows.append(row)
    return pd.DataFrame(rows)
