"""Unlooped baselines of several Chronos models on Chronos Benchmark II (zero-shot).

Sanity check for the evaluation pipeline and the reference every looping result is compared to.
Scores are aggregated as the geometric mean over tasks of (model metric / seasonal-naive metric).
"""

from __future__ import annotations

import argparse
import warnings

import pandas as pd

from tsfm_looping.data import load_suite
from tsfm_looping.evaluate import score, seasonal_naive, summarize
from tsfm_looping.models import load_pipeline
from tsfm_looping.runner import RESULTS_DIR, run_plans

warnings.filterwarnings("ignore")

DEFAULT_MODELS = ["chronos-2-small", "chronos-2", "chronos-3-mini", "chronos-3-small", "chronos-bolt-small"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--max-series", type=int, default=128)
    args = ap.parse_args()

    tasks = load_suite(max_series=args.max_series, split="all")
    out_dir = RESULTS_DIR / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    snaive = pd.DataFrame([{"task": t.name, **score(t, seasonal_naive(t))} for t in tasks])
    snaive.to_csv(out_dir / "seasonal_naive.csv", index=False)

    rows = []
    for name in args.models:
        pipe = load_pipeline(name)
        df = run_plans(pipe, tasks, [None], out_dir / f"{name}.csv", name)
        s = summarize(df, snaive).iloc[0].to_dict()
        rows.append({"model": name, "MASE_vs_snaive": s["MASE_rel"], "WQL_vs_snaive": s["WQL_rel"],
                     "seconds": df["seconds"].sum()})
        del pipe
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
