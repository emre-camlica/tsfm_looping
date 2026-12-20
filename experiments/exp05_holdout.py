"""Re-test the best dev-split loop configurations on unseen test datasets.

Picking the best of many configurations on the same tasks it is scored on overstates the gain.
Here the top configurations from exp03 (ranked on dev tasks) and the fixed recipe of
"Training-Free Looped Transformers" (rk_anchor, K=3, beta=0.5, mid 4 layers; chosen without
looking at any data) are evaluated on the held-out test tasks.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from tsfm_looping.data import load_suite
from tsfm_looping.evaluate import summarize
from tsfm_looping.looping import LoopSpec, spec_from_row
from tsfm_looping.models import get_stack, load_pipeline
from tsfm_looping.runner import RESULTS_DIR, run_plans

warnings.filterwarnings("ignore")


def top_dev_specs(dev_csv, top: int) -> list[LoopSpec]:
    df = pd.read_csv(dev_csv)
    s = summarize(df, df[df["plan"] == "baseline"])
    s = s[s["plan"] != "baseline"].copy()
    s["score"] = 0.5 * (np.log(s["MASE_rel"]) + np.log(s["WQL_rel"]))
    best = s.nsmallest(top, "score")["plan"].tolist()
    rows = df[df["plan"].isin(best)].drop_duplicates("plan").set_index("plan").loc[best]
    return [spec_from_row(r) for _, r in rows.iterrows()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos-2")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--max-series", type=int, default=128)
    ap.add_argument("--max-points", type=int, default=131072, help="per-task cap on context points")
    args = ap.parse_args()

    out_dir = RESULTS_DIR / args.model
    pipe = load_pipeline(args.model)
    st = get_stack(pipe)
    mid = (st.min_start + st.max_end + 1) // 2
    paper = LoopSpec(mid - 2, mid + 1, k=3, strategy="rk_anchor", beta=0.5)
    specs = top_dev_specs(out_dir / "loop_sweep_dev.csv", args.top)
    plans = [None, paper] + [s for s in specs if s != paper]
    print("selected on dev:", [s.label for s in specs], flush=True)

    tasks = load_suite(max_series=args.max_series, split="test", max_points=args.max_points)
    df = run_plans(pipe, tasks, plans, out_dir / "holdout_test.csv", args.model)
    s = summarize(df, df[df["plan"] == "baseline"])
    print(s.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
