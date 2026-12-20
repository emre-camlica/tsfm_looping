"""Resumable evaluation of many loop plans; results are appended to a CSV after every plan."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from .data import EvalTask
from .evaluate import evaluate_plan, gmean
from .looping import Plan, plan_label

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def run_plans(
    pipe,
    tasks: list[EvalTask],
    plans: list[Plan],
    out_csv: Path,
    model_name: str,
    batch_size: int = 64,
) -> pd.DataFrame:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_csv.exists():
        done = set(pd.read_csv(out_csv)["plan"].unique())

    labels = [plan_label(p) for p in plans]
    todo = [p for p, lab in zip(plans, labels) if lab not in done]
    print(f"[{model_name}] {len(plans)} plans, {len(plans) - len(todo)} already done -> {out_csv}", flush=True)

    base = None
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        if "baseline" in set(prev["plan"]):
            base = prev[prev["plan"] == "baseline"].set_index("task")

    for i, plan in enumerate(todo, 1):
        t0 = time.perf_counter()
        df = evaluate_plan(pipe, tasks, plan, batch_size)
        df.insert(0, "model", model_name)
        df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        msg = f"  [{i}/{len(todo)}] {plan_label(plan):34s} {time.perf_counter() - t0:6.1f}s"
        if plan is None:
            base = df.set_index("task")
        elif base is not None:
            d = df.set_index("task")
            msg += "  MASE x{:.4f}  WQL x{:.4f}".format(
                gmean(d["MASE"] / base.loc[d.index, "MASE"]), gmean(d["WQL"] / base.loc[d.index, "WQL"])
            )
        print(msg, flush=True)
    return pd.read_csv(out_csv)
