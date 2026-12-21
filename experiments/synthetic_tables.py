"""Print the tables of report/synthetic.md from the results of exp08 and exp09.

Part 1 reads results/synthetic/summary.csv. Part 2 also reads the per-series losses that exp08/exp09
store under data_cache/synthetic_eval/n500_s0 (needed for the paired comparisons between models).
All numbers are WQL. "Gap" is the error relative to the ideal forecast minus 1, in percent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tsfm_looping.runner import RESULTS_DIR
from tsfm_looping.synth_eval import eval_dir, load_losses, ratio_ci, unit_path

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

TASKS = ["ar_p2", "ar_p4", "ar_p8", "ar_p16", "ar_p32", "sines_k1", "sines_k2", "sines_k4", "sines_k8",
         "nonlinear_c0", "nonlinear_c1", "nonlinear_c2", "nonlinear_c4", "nonlinear_c8"]
HELD_OUT = {"ar_p2", "ar_p4", "ar_p8", "ar_p16", "ar_p32", "sines_k8", "nonlinear_c4", "nonlinear_c8"}
ARMS = ["syn_plain", "syn_loop", "syn_deep"]
SEEDS = (0, 1)
LABEL = {1: "baseline", **{k: f"naive[2-3]x{k}" for k in range(2, 7)}}


def pct(x):
    return (x - 1) * 100


def fmt(p, lo, hi):
    return f"{pct(p):+.1f} [{pct(lo):+.1f}, {pct(hi):+.1f}]"


def part1(s: pd.DataFrame):
    print("=== Table 1. Gap to the ideal forecast (%), models without training, 95% interval ===")
    rows = []
    for t in TASKS:
        d = s[s.task == t]
        r = {"task": t}
        for src, plan, name in [("reference", "linear", "linear fit"), ("chronos-2", "baseline", "chronos-2"),
                                ("chronos-2-small", "baseline", "chronos-2-small")]:
            x = d[(d.source == src) & (d.plan == plan)].iloc[0]
            r[name] = fmt(x.vs_ideal, x.vs_ideal_lo, x.vs_ideal_hi)
        x = d[(d.source == "chronos-2") & (d.plan == "baseline")].iloc[0]
        r["chronos-2 by step block 1-16 / 17-32 / 33-48 / 49-64"] = " / ".join(
            f"{pct(x[f'vs_ideal_b{b}']):+.0f}" for b in range(1, 5))
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== Chronos-2, one middle layer skipped: WQL change vs. full model (%), mean over layers 1-10 ===")
    sk = s[(s.source == "chronos-2") & s.plan.str.startswith("path")].copy()
    sk["layer"] = sk.plan.map(lambda p: sorted(set(range(12)) - set(map(int, p.split("_")[1].split("-"))))[0])
    piv = pct(sk.pivot_table(index="task", columns="layer", values="vs_base", sort=False)).loc[TASKS]
    piv["mean"] = piv.mean(axis=1)
    print(piv.round(1).to_string())

    for src in ["chronos-2", "chronos-2-small"]:
        print(f"\n=== {src}, looping without training: WQL change vs. no loop (%), 95% interval ===")
        lp = s[(s.source == src) & (s.plan.str.startswith("naive") | s.plan.str.startswith("euler"))]
        print(pct(lp.pivot_table(index="task", columns="plan", values="vs_base", sort=False)).loc[TASKS]
              .round(1).to_string())
        best = []
        for t in TASKS:
            d = lp[lp.task == t].sort_values("vs_base").iloc[0]
            best.append({"task": t, "best": d.plan, "change": fmt(d.vs_base, d.vs_base_lo, d.vs_base_hi)})
        print(pd.DataFrame(best).to_string(index=False))


def part2():
    root = eval_dir(500, 0)
    ideal = load_losses(unit_path(root, "reference", "ideal"))
    boot = np.random.default_rng(0).integers(0, 500, size=(2000, 500))
    sources = {"pretrained": "chronos-2-small",
               **{f"{a}_s{s}": f"chronos-2-small/{a}_s{s}" for a in ARMS for s in SEEDS}}
    pin = {}  # (model, K) -> task -> per-series pinball loss summed over steps
    for name, src in sources.items():
        for k in LABEL:
            losses = load_losses(unit_path(root, src, LABEL[k]))
            pin[name, k] = {t: losses[t]["pinball"].sum(1) for t in TASKS}

    def gap(name, k, t):
        return float(pct(pin[name, k][t].sum() / ideal[t]["pinball"].sum()))

    print("\n=== Table 2. Gap to the ideal forecast (%), mean of the two seeds (* = level not seen in training) ===")
    rows = []
    for t in TASKS:
        r = {"task": t + (" *" if t in HELD_OUT else ""), "pretrained K1": gap("pretrained", 1, t)}
        for arm in ARMS:
            for k in (1, 4):
                if arm == "syn_plain" and k == 4:
                    continue
                r[f"{arm} K{k}"] = np.mean([gap(f"{arm}_s{s}", k, t) for s in SEEDS])
        rows.append(r)
    print(pd.DataFrame(rows).round(1).to_string(index=False))

    print("\n=== Gap (%) at K = 1..6, per model ===")
    for t in ["sines_k4", "sines_k8", "nonlinear_c4", "nonlinear_c8", "ar_p32"]:
        print(f"-- {t}")
        print(pd.DataFrame([{"model": n, **{f"K{k}": gap(n, k, t) for k in LABEL}} for n in sources])
              .round(1).to_string(index=False))

    print("\n=== Table 3. Looped model at K=4 vs. plain fine-tune at K=1, same seed: WQL change (%), 95% interval ===")
    rows = []
    for t in TASKS:
        r = {"task": t + (" *" if t in HELD_OUT else "")}
        for arm in ["syn_loop", "syn_deep"]:
            for s in SEEDS:
                for k in (1, 4):
                    x = ratio_ci(pin[f"{arm}_s{s}", k][t], pin[f"syn_plain_s{s}", 1][t], boot)
                    r[f"{arm}_s{s} K{k}"] = fmt(*x)
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== Training loss over the last 500 steps ===")
    for a in ARMS:
        for s in SEEDS:
            log = pd.read_csv(RESULTS_DIR / "chronos-2-small" / "finetune" / f"{a}_s{s}" / "train_log.csv").tail(500)
            if "loss_pass1" in log:
                print(f"{a}_s{s} by pass:", " ".join(f"{log[f'loss_pass{j}'].mean():.3f}" for j in range(1, 5)))
            else:
                print(f"{a}_s{s} by K:", " ".join(f"K{k}={v:.3f}" for k, v in log.groupby("k")["loss"].mean().items()))


if __name__ == "__main__":
    part1(pd.read_csv(RESULTS_DIR / "synthetic" / "summary.csv"))
    part2()
