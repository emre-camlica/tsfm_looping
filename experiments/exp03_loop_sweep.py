"""Training-free looping sweep: window size x position x loop count x strategy.

Mirrors the setup of "Training-Free Looped Transformers" (Chen et al., 2026) on a frozen TSFM.
Run on the 'dev' tasks; the best configurations are re-tested on unseen 'test' tasks by exp05.
"""

from __future__ import annotations

import argparse
import warnings

from tsfm_looping.data import load_suite
from tsfm_looping.looping import LoopSpec
from tsfm_looping.models import get_stack, load_pipeline
from tsfm_looping.runner import RESULTS_DIR, run_plans

warnings.filterwarnings("ignore")


def windows(lo: int, hi: int, sizes: list[int], stride: int) -> list[tuple[int, int]]:
    out = []
    for n in sizes:
        step = 1 if n == 1 else stride
        for a in range(lo, hi - n + 2, step):
            out.append((a, a + n - 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos-2")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-series", type=int, default=128)
    ap.add_argument("--max-points", type=int, default=131072, help="per-task cap on context points")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--grid", nargs="+", default=["naive:2", "euler:3", "rk_anchor:3"],
                    help="strategy:K[,K...] entries, e.g. euler:2,3")
    ap.add_argument("--beta", type=float, default=0.5)
    args = ap.parse_args()

    pipe = load_pipeline(args.model)
    st = get_stack(pipe)
    tasks = load_suite(max_series=args.max_series, split=args.split, max_points=args.max_points)

    plans = [None]
    for entry in args.grid:
        strategy, ks = entry.split(":")
        for k in map(int, ks.split(",")):
            for a, b in windows(st.min_start, st.max_end, args.sizes, args.stride):
                plans.append(LoopSpec(a, b, k=k, strategy=strategy, beta=args.beta))
    run_plans(pipe, tasks, plans, RESULTS_DIR / args.model / f"loop_sweep_{args.split}.csv", args.model)


if __name__ == "__main__":
    main()
