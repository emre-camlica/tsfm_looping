"""Synthetic series, stage 2: fine-tune Chronos-2-small on easy synthetic series, test on harder ones.

Training data: 1-4 sine waves and nonlinear autoregression of strength 0-2 (20,000 series,
synthetic.make_training_series). Test: the stage-1 suite of exp08 (500 series per task), whose
hardest levels (8 sine waves, nonlinear strength 4 and 8) and the whole autoregression family are
never seen in training.

Three arms, two seeds each, 2000 steps of batch 32, input 1024 steps, horizon 64:
  syn_plain   plain fine-tune (no loop)
  syn_loop    layers 2-3 repeated, K ~ U{1..4} per step (as in the pilot)
  syn_deep    layers 2-3 repeated, loss after every pass 1..4 (weights 1:2:3:4)

Every run, and the untouched model, is then evaluated with K = 1..6 passes through layers 2-3.
Runs with a checkpoint and finished evaluations are skipped, so the script can be restarted.
"""

from __future__ import annotations

import tsfm_looping  # noqa: F401  (sets torch backend flags before torch is imported)

import argparse
import warnings

from tsfm_looping.looping import LoopSpec
from tsfm_looping.models import load_pipeline
from tsfm_looping.runner import RESULTS_DIR
from tsfm_looping.synth_eval import eval_dir, load_tasks, run_unit, save_references, summarize
from tsfm_looping.train import TrainConfig, load_finetuned, run_dirs, train

warnings.filterwarnings("ignore")

COMMON = dict(data="synthetic", context_length=1024, prediction_length=64)
ARMS = {
    "syn_plain": dict(),
    "syn_loop": dict(loop_start=2, loop_end=3),
    "syn_deep": dict(loop_start=2, loop_end=3, deep_supervision=True),
}
RUNS = {f"{arm}_s{seed}": dict(COMMON, seed=seed, **kw) for seed in (0, 1) for arm, kw in ARMS.items()}
K_EVAL = (1, 2, 3, 4, 5, 6)


def plan(k: int):
    return None if k == 1 else LoopSpec(2, 3, k=k, strategy="naive")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--suffix", default="", help="appended to run names (e.g. for smoke tests)")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    names = [r + args.suffix for r in args.runs]
    if not args.skip_train:
        for run, name in zip(args.runs, names):
            cfg = TrainConfig(run=name, model="chronos-2-small", steps=args.steps, device=args.device, **RUNS[run])
            if (run_dirs(cfg)[0] / "model.pt").exists():
                print(f"[{cfg.run}] checkpoint exists, skipping", flush=True)
                continue
            print(f"[{cfg.run}] {cfg}", flush=True)
            print(f"[{cfg.run}] saved {train(cfg)}", flush=True)

    if args.skip_eval:
        return
    root = eval_dir(args.n, 0)
    tasks = load_tasks(args.n, 0)
    save_references(root, tasks)
    pipe = load_pipeline("chronos-2-small", args.device)
    print("[chronos-2-small] K = 1..6", flush=True)
    for k in K_EVAL:
        run_unit(root, pipe, tasks, plan(k), "chronos-2-small", args.batch_size, 6)
    del pipe
    for name in names:
        pipe, injection, _ = load_finetuned(name, "chronos-2-small", args.device)
        print(f"[{name}] K = 1..6", flush=True)
        for k in K_EVAL:
            run_unit(root, pipe, tasks, plan(k), f"chronos-2-small/{name}", args.batch_size, 6, injection)
        del pipe, injection

    if args.n == 500:
        out = RESULTS_DIR / "synthetic"
        out.mkdir(parents=True, exist_ok=True)
        summarize(root, tasks).to_csv(out / "summary.csv", index=False)
        print(f"summary -> {out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
