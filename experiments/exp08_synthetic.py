"""Synthetic series with a known best forecast (stage 1: no training).

How far do Chronos-2 and Chronos-2-small fall short of the ideal forecast as the series get harder,
and does depth matter there? Depth is probed three ways: the 12-layer against the 6-layer model,
skipping one middle layer, and training-free looping (plain repetition and small steps). The five
pilot fine-tunes of exp06 are also run with K = 1..4 passes through layers 2-3.

Tasks come from src/tsfm_looping/synthetic.py: 14 tasks (3 families x difficulty levels), 500 series
each, cached in data_cache/synthetic/. For every configuration, per-series losses are stored in
data_cache/synthetic_eval/n<N>_s<seed>/ (finished configurations are skipped when the script is rerun), and the
summary with bootstrap intervals over series goes to results/synthetic/summary.csv.
"""

from __future__ import annotations

import tsfm_looping  # noqa: F401  (sets torch backend flags before torch is imported)

import argparse
import warnings

from tsfm_looping.looping import LoopSpec, Path
from tsfm_looping.models import get_stack, load_pipeline
from tsfm_looping.runner import RESULTS_DIR
from tsfm_looping.synth_eval import eval_dir, load_tasks, run_unit, save_references, summarize
from tsfm_looping.train import load_finetuned

warnings.filterwarnings("ignore")

OUT_DIR = RESULTS_DIR / "synthetic"
FINETUNED = ["control_s0", "control_s1", "loop23_s0", "loop23_s1", "loop23_inject_s0"]


def skip(i: int, n: int) -> Path:
    return Path(tuple(j for j in range(n) if j != i))


def loop_plans(windows) -> list:
    plans = []
    for a, b in windows:
        plans += [LoopSpec(a, b, k=k, strategy="naive") for k in (2, 3, 4)]
        plans += [LoopSpec(a, b, k=k, strategy="euler") for k in (2, 4)]
    return plans


PLANS = {
    "chronos-2": [None] + [skip(i, 12) for i in range(1, 11)] + loop_plans([(6, 6), (4, 7), (8, 9), (10, 10)]),
    "chronos-2-small": [None] + [skip(i, 6) for i in range(1, 5)] + loop_plans([(2, 3)]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="*", default=["chronos-2", "chronos-2-small"])
    ap.add_argument("--finetuned", nargs="*", default=FINETUNED)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    root = eval_dir(args.n, args.seed)
    tasks = load_tasks(args.n, args.seed)
    save_references(root, tasks)

    if not args.summary_only:
        for model in args.models:
            pipe = load_pipeline(model, args.device)
            print(f"[{model}] {len(PLANS[model])} configurations", flush=True)
            n_layers = get_stack(pipe).num_layers
            for plan in PLANS[model]:
                run_unit(root, pipe, tasks, plan, model, args.batch_size, n_layers)
            del pipe
        for run in args.finetuned:
            pipe, injection, _ = load_finetuned(run, "chronos-2-small", args.device)
            print(f"[{run}] K = 1..4 on layers 2-3", flush=True)
            for k in (1, 2, 3, 4):
                plan = None if k == 1 else LoopSpec(2, 3, k=k, strategy="naive")
                run_unit(root, pipe, tasks, plan, f"chronos-2-small/{run}", args.batch_size, 6, injection)
            del pipe, injection

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize(root, tasks)
    default = args.n == 500 and args.seed == 0
    summary.to_csv(OUT_DIR / ("summary.csv" if default else f"summary_n{args.n}_s{args.seed}.csv"), index=False)
    piv = summary[summary.plan == "baseline"].pivot_table(index="task", columns="source", values="vs_ideal",
                                                          sort=False)
    print("\nWQL relative to the ideal forecast (unlooped models):")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
