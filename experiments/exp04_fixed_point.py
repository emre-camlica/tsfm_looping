"""Fixed-point view of looping (Deep Equilibrium Models; Looped Models Done Right, Part II).

(a) Residual traces: iterate a window naively up to K_max times and record the relative residual
    ||g(x) - x|| / ||x|| per iteration. A shrinking residual means the window behaves like a
    contraction with a fixed point; a constant or growing one means looping keeps moving the state.
(b) Loop-count scaling: forecast accuracy vs K for naive looping (runs the residual ODE to t = K)
    and damped Euler sub-steps (refines the t = 1 endpoint), as in Fig. 4 of Training-Free Looped
    Transformers.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from tsfm_looping.data import load_suite
from tsfm_looping.evaluate import forecast
from tsfm_looping.looping import LoopSpec, looped
from tsfm_looping.models import get_stack, load_pipeline
from tsfm_looping.runner import RESULTS_DIR, run_plans

warnings.filterwarnings("ignore")


def residual_traces(pipe, tasks, windows, k_max: int) -> pd.DataFrame:
    rows = []
    for a, b in windows:
        per_task = []
        for task in tasks:
            with looped(pipe, LoopSpec(a, b, k=k_max, strategy="naive"), record=True) as mods:
                forecast(pipe, task)
            per_task.append(np.mean(np.array(mods[0].traces), axis=0))  # mean over forward calls
        trace = np.mean(np.stack(per_task), axis=0)
        for it, r in enumerate(trace, 1):
            rows.append({"window": f"[{a}-{b}]", "start": a, "end": b, "iteration": it, "rel_residual": r})
        print(f"  [{a}-{b}] residual: " + " ".join(f"{r:.3f}" for r in trace), flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos-2")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--k-max", type=int, default=16)
    ap.add_argument("--trace-series", type=int, default=32)
    ap.add_argument("--max-series", type=int, default=128)
    ap.add_argument("--max-points", type=int, default=131072, help="per-task cap on context points")
    args = ap.parse_args()

    pipe = load_pipeline(args.model)
    st = get_stack(pipe)
    n, lo, hi = st.num_layers, st.min_start, st.max_end
    out_dir = RESULTS_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    # (a) every single layer, the mid-stack 4-layer block, and the whole loopable stack
    mid = (lo + hi + 1) // 2
    windows = [(i, i) for i in range(lo, hi + 1)] + [(mid - 2, mid + 1), (lo, hi)]
    trace_tasks = load_suite(max_series=args.trace_series, split=args.split, max_points=args.max_points)
    print(f"(a) residual traces, K_max={args.k_max}", flush=True)
    residual_traces(pipe, trace_tasks, windows, args.k_max).to_csv(
        out_dir / f"residual_traces_{args.split}.csv", index=False
    )

    # (b) accuracy vs K on a single mid layer and on the mid 4-layer block
    print("(b) loop-count scaling", flush=True)
    tasks = load_suite(max_series=args.max_series, split=args.split, max_points=args.max_points)
    plans = [None]
    for a, b in [(mid, mid), (mid - 2, mid + 1)]:
        for strategy in ["naive", "euler"]:
            for k in [2, 3, 4, 8]:
                plans.append(LoopSpec(a, b, k=k, strategy=strategy))
    run_plans(pipe, tasks, plans, out_dir / f"k_scaling_{args.split}.csv", args.model)


if __name__ == "__main__":
    main()
