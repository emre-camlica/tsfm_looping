"""Single-layer edits (Dr.LLM-style skip / repeat) on a frozen model.

For every editable layer i, evaluate the execution path with layer i removed (skip) and with
layer i applied twice in a row (repeat). This maps which layers are redundant and which tolerate
re-application, the precondition for both training-free looping and learned routing.
"""

from __future__ import annotations

import argparse
import warnings

from tsfm_looping.data import load_suite
from tsfm_looping.looping import Path
from tsfm_looping.models import get_stack, load_pipeline
from tsfm_looping.runner import RESULTS_DIR, run_plans

warnings.filterwarnings("ignore")


def edit_paths(n: int, lo: int, hi: int) -> list[Path]:
    """lo..hi: layers that may be skipped or repeated."""
    plans = []
    for i in range(lo, hi + 1):
        plans.append(Path(tuple(j for j in range(n) if j != i)))  # skip i
        plans.append(Path(tuple(sorted(list(range(n)) + [i]))))  # repeat i
    return plans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos-2")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-series", type=int, default=128)
    ap.add_argument("--max-points", type=int, default=131072, help="per-task cap on context points")
    args = ap.parse_args()

    pipe = load_pipeline(args.model)
    st = get_stack(pipe)
    n = st.num_layers
    # Chronos-3's last block and Chronos-Bolt's first block have fixed roles (see models.get_stack)
    lo, hi = st.min_start, min(st.max_end, n - 1)
    tasks = load_suite(max_series=args.max_series, split=args.split, max_points=args.max_points)
    plans = [None] + edit_paths(n, lo, hi)
    run_plans(pipe, tasks, plans, RESULTS_DIR / args.model / f"layer_edits_{args.split}.csv", args.model)


if __name__ == "__main__":
    main()
