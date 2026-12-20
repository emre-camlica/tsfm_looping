"""Download and cache the evaluation tasks (Chronos Benchmark II) as subsampled arrays."""

import argparse
import time

from tsfm_looping.data import load_suite, split_task_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-series", type=int, nargs="+", default=[128, 256])
    args = ap.parse_args()
    dev = set(split_task_names(split="dev"))
    for m in args.max_series:
        t0 = time.time()
        tasks = load_suite(max_series=m)
        print(f"max_series={m}: {len(tasks)} tasks in {time.time() - t0:.0f}s")
        for t in tasks:
            lengths = [len(x) for x in t.past]
            print(f"  {'dev ' if t.name in dev else 'test'} {t.name:32s} N={t.n_series:4d}/{t.n_series_total:6d} "
                  f"H={t.horizon:3d} s={t.seasonality:3d} len={min(lengths)}..{max(lengths)}")


if __name__ == "__main__":
    main()
