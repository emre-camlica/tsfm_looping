"""From-scratch looped models, phase 1: is there a depth gap on sine waves, and how much does a loop close?

Three small Chronos-2 models (scratch.py: width 128, entry layer + 2-layer middle block + exit layer)
are trained from random weights on sums of 1-4 sine waves (fresh series at every step):

  shallow   4 layers, the middle block once                       (1.3M parameters)
  deep      10 layers, separate weights                           (2.9M parameters; the computation of K = 4)
  looped    4 layers, middle block repeated K ~ U{1..4} times,     (1.3M parameters)
            input added back from the second pass on

Every model is then evaluated on the 500-series test suite of exp08 (8 sine waves and every other
family are never seen in training); the looped model with K = 1..8 passes. Finished runs and
evaluations are skipped, so the script can be restarted.
"""

from __future__ import annotations

import tsfm_looping  # noqa: F401  (sets torch backend flags before torch is imported)

import argparse
import warnings

import pandas as pd

from tsfm_looping import scratch as SC
from tsfm_looping.runner import RESULTS_DIR
from tsfm_looping.synth_eval import eval_dir, load_tasks, save_references, summarize

warnings.filterwarnings("ignore")

TRAIN_TASKS = ("sines_k1", "sines_k2", "sines_k3", "sines_k4")
ARMS = {
    "shallow": dict(arch="shallow"),
    "deep": dict(arch="deep"),
    "looped": dict(arch="looped", train_mode="random", injection=True),
}
K_EVAL = tuple(range(1, 9))


def runs(arms, seeds, steps, suffix=""):
    return {f"sines_{arm}_s{seed}{suffix}": dict(tasks=TRAIN_TASKS, steps=steps, log_every=500, seed=seed, **ARMS[arm])
            for seed in seeds for arm in arms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--suffix", default="", help="appended to run names (e.g. for smoke tests)")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    selected = runs(args.arms, args.seeds, args.steps, args.suffix)
    if not args.skip_train:
        for name, kw in selected.items():
            cfg = SC.ScratchConfig(run=name, device=args.device, **kw)
            if (SC.run_dirs(name)[0] / "model.pt").exists():
                print(f"[{name}] checkpoint exists, skipping", flush=True)
                continue
            print(f"[{name}] {cfg}", flush=True)
            print(f"[{name}] saved {SC.train(cfg)}", flush=True)

    root = eval_dir(args.n, 0)
    tasks = load_tasks(args.n, 0)
    save_references(root, tasks)
    for name in selected:
        print(f"[{name}] evaluating", flush=True)
        SC.evaluate(name, tasks, root, ks=K_EVAL, device=args.device)

    s = summarize(root, tasks)
    s = s[s.source.str.startswith("scratch/sines_")]  # leave out the debugging runs
    if args.n == 500 and not args.suffix:
        out = RESULTS_DIR / "scratch"
        out.mkdir(parents=True, exist_ok=True)
        s.to_csv(out / "summary.csv", index=False)
        print(f"summary -> {out / 'summary.csv'}", flush=True)
    sines = s[s.family == "sines"].copy()
    sines["gap %"] = (100 * (sines.vs_ideal - 1)).round(1)
    table = sines[sines.source.isin([f"scratch/{n}" for n in selected])].pivot_table(
        index=["source", "plan"], columns="task", values="gap %", sort=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print("gap to the ideal forecast (%) on sine waves\n", table.to_string())


if __name__ == "__main__":
    main()
