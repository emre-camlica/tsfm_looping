"""Evaluate the pilot fine-tunes (exp06) at loop counts K = 1..6.

Every model, including the original pretrained one, is run on the looped window at each K
(K = 1 is the unlooped model). All 27 Chronos Benchmark II tasks are used, on two independent
random samples of series per task: the gap between the two samples shows how much of a difference
is sampling noise. Scores are reported relative to the pretrained model at K = 1 on the same sample.

Results are appended to results/<model>/finetune/eval.csv; finished (run, sample, K) rows are skipped.
"""

from __future__ import annotations

import tsfm_looping  # noqa: F401  (sets torch backend flags before torch is imported)

import argparse
import time
import warnings

import pandas as pd

from tsfm_looping.data import load_suite
from tsfm_looping.evaluate import evaluate_plan, summarize
from tsfm_looping.looping import LoopSpec
from tsfm_looping.train import RESULTS_DIR, load_finetuned

warnings.filterwarnings("ignore")

DEFAULT_RUNS = ["pretrained", "control_s0", "loop23_s0", "loop23_inject_s0", "control_s1", "loop23_s1"]


def summary_tables(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed, d in df.groupby("sample_seed"):
        ref = d[(d["run"] == "pretrained") & (d["k_eval"] == 1)]
        for (run, k), g in d.groupby(["run", "k_eval"], sort=False):
            s = summarize(g, ref).iloc[0]
            rows.append({"sample_seed": seed, "run": run, "K": k, "MASE_rel": s["MASE_rel"],
                         "WQL_rel": s["WQL_rel"], "WQL_wins": s["WQL_wins"], "n_tasks": s["n_tasks"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos-2-small")
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--ks", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--window", nargs=2, type=int, default=[2, 3])
    ap.add_argument("--sample-seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--max-series", type=int, default=64)
    ap.add_argument("--max-points", type=int, default=65536)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = RESULTS_DIR / args.model / "finetune" / (args.out or "eval.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["run", "sample_seed", "k_eval"])
    done_keys = set(zip(done["run"], done["sample_seed"].astype(int), done["k_eval"].astype(int)))

    suites = {s: load_suite("chronos_zeroshot", max_series=args.max_series, split="all", seed=s,
                            max_points=args.max_points) for s in args.sample_seeds}
    start, end = args.window

    for run in args.runs:
        todo = [(s, k) for s in args.sample_seeds for k in args.ks if (run, s, k) not in done_keys]
        if not todo:
            print(f"[{run}] all done")
            continue
        pipe, injection, _ = load_finetuned(run, args.model, args.device)
        for s, k in todo:
            plan = None if k == 1 else LoopSpec(start, end, k=k, strategy="naive")
            t0 = time.perf_counter()
            df = evaluate_plan(pipe, suites[s], plan, args.batch_size, injection=injection)
            df.insert(0, "k_eval", k)
            df.insert(0, "sample_seed", s)
            df.insert(0, "run", run)
            df.to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"[{run}] sample {s} K={k}  {time.perf_counter() - t0:.1f}s", flush=True)
        del pipe, injection

    table = summary_tables(pd.read_csv(out))
    table.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    for metric in ("WQL_rel", "MASE_rel"):
        piv = table.pivot_table(index=["run"], columns=["sample_seed", "K"], values=metric, sort=False)
        print(f"\n{metric} vs pretrained K=1 (columns: sample seed, K)")
        print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
