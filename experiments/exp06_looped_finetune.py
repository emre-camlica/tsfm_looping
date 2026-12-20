"""Pilot: fine-tune Chronos-2-small with a looped middle window, against an unlooped control.

Runs (each 2000 steps of batch 32 on the Chronos training corpus):
  control_s0, control_s1   plain fine-tune (separates "fine-tuning changed it" from "looping did")
  loop23_s0, loop23_s1     layers 2-3 looped naively, K ~ U{1..4} per step
  loop23_inject_s0         as loop23, plus Huginn-style input injection

Runs that already have a checkpoint are skipped, so the script can be restarted.
"""

from __future__ import annotations

import tsfm_looping  # noqa: F401  (sets torch backend flags before torch is imported)

import argparse
import warnings

from tsfm_looping.train import TrainConfig, run_dirs, train

warnings.filterwarnings("ignore")

RUNS = {
    "control_s0": dict(seed=0),
    "loop23_s0": dict(loop_start=2, loop_end=3, seed=0),
    "loop23_inject_s0": dict(loop_start=2, loop_end=3, injection=True, seed=0),
    "control_s1": dict(seed=1),
    "loop23_s1": dict(loop_start=2, loop_end=3, seed=1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos-2-small")
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--suffix", default="", help="appended to run names (e.g. for smoke tests)")
    args = ap.parse_args()

    for name in args.runs:
        cfg = TrainConfig(run=name + args.suffix, model=args.model, steps=args.steps, device=args.device,
                          **RUNS[name])
        if (run_dirs(cfg)[0] / "model.pt").exists():
            print(f"[{cfg.run}] checkpoint exists, skipping")
            continue
        print(f"[{cfg.run}] {cfg}", flush=True)
        path = train(cfg)
        print(f"[{cfg.run}] saved {path}", flush=True)


if __name__ == "__main__":
    main()
