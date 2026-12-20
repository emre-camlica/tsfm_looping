"""Figures for the looping experiments (static PNGs in results/<model>/figures)."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from tsfm_looping.evaluate import summarize  # noqa: E402
from tsfm_looping.runner import RESULTS_DIR  # noqa: E402

# reference palette (dataviz skill): categorical slots in fixed order, text inks, diverging pair
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
             "#0e3d7e"]
DIVERGING = LinearSegmentedColormap.from_list(
    "bgr", ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f8c4c4", "#ec6a6a", "#b42d2e"]
)
STRATEGY_COLOR = {"naive": SERIES[0], "euler": SERIES[1], "rk_anchor": SERIES[2]}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})


def pct(ratio):
    return 100.0 * (np.asarray(ratio, dtype=float) - 1.0)


def rel_summary(df: pd.DataFrame) -> pd.DataFrame:
    s = summarize(df, df[df["plan"] == "baseline"])
    meta = df.drop_duplicates("plan").set_index("plan")
    cols = [c for c in ["start", "end", "k", "strategy", "mode", "path"] if c in meta.columns]
    return s.join(meta[cols], on="plan")


def fig_layer_edits(model: str, out_dir):
    f = RESULTS_DIR / model / "layer_edits_dev.csv"
    if not f.exists():
        return
    s = rel_summary(pd.read_csv(f))
    s = s[s["plan"] != "baseline"].copy()
    n = int(max(max(map(int, p.split())) for p in s["path"]) + 1)

    def edit(path):
        order = list(map(int, path.split()))
        if len(order) < n:
            return "skip", next(i for i in range(n) if i not in order)
        return "repeat", next(i for i in range(n) if order.count(i) == 2)

    s[["edit", "layer"]] = s["path"].apply(lambda p: pd.Series(edit(p)))
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    width = 0.38
    for ax, kind in zip(axes, ["skip", "repeat"]):
        d = s[s["edit"] == kind].sort_values("layer")
        x = d["layer"].to_numpy()
        for j, (m, c) in enumerate([("MASE", SERIES[0]), ("WQL", SERIES[1])]):
            ax.bar(x + (j - 0.5) * width, pct(d[f"{m}_rel"]), width=width - 0.04, color=c, label=m)
        ax.axhline(0, color=TEXT2, linewidth=1)
        ax.set_ylabel("change vs. unedited (%)")
        ax.set_title(f"{kind.capitalize()} one layer", loc="left")
    axes[0].legend(loc="upper right", ncols=2)
    axes[1].set_xlabel("layer index")
    axes[1].set_xticks(range(n))
    fig.suptitle(f"{model}: single-layer edits (lower is better)", x=0.01, ha="left", color=TEXT)
    fig.savefig(out_dir / "layer_edits.png")
    plt.close(fig)


def fig_sweep(model: str, out_dir):
    f = RESULTS_DIR / model / "loop_sweep_dev.csv"
    if not f.exists():
        return
    s = rel_summary(pd.read_csv(f))
    s = s[s["plan"] != "baseline"].copy()
    s["size"] = (s["end"] - s["start"] + 1).astype(int)
    s["start"] = s["start"].astype(int)
    s["k"] = s["k"].astype(int)
    strategies = [x for x in ["naive", "euler", "rk_anchor"] if x in set(s["strategy"])]
    ks = sorted(s["k"].unique())
    sizes = sorted(s["size"].unique())
    starts = sorted(s["start"].unique())
    for metric in ["WQL", "MASE"]:
        vals = pct(s[f"{metric}_rel"])
        lim = max(abs(np.nanmin(vals)), abs(np.nanmax(vals)), 0.5)
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
        fig, axes = plt.subplots(len(ks), len(strategies), figsize=(3.6 * len(strategies), 1.2 + 1.0 * len(sizes) * len(ks)),
                                 squeeze=False, sharex=True, sharey=True)
        for r, k in enumerate(ks):
            for c, strat in enumerate(strategies):
                ax = axes[r, c]
                grid = np.full((len(sizes), len(starts)), np.nan)
                d = s[(s["k"] == k) & (s["strategy"] == strat)]
                for _, row in d.iterrows():
                    grid[sizes.index(row["size"]), starts.index(row["start"])] = pct(row[f"{metric}_rel"])
                im = ax.imshow(grid, cmap=DIVERGING, norm=norm, aspect="auto", origin="lower")
                ax.grid(False)
                if np.isfinite(grid).any():
                    i, j = np.unravel_index(np.nanargmin(grid), grid.shape)
                    ax.text(j, i, f"{grid[i, j]:+.1f}", ha="center", va="center", fontsize=8, color=TEXT,
                            fontweight="bold")
                ax.set_title(f"{strat}, K={k}", loc="left", fontsize=10)
                ax.set_xticks(range(len(starts)), starts, fontsize=8)
                ax.set_yticks(range(len(sizes)), sizes)
                if c == 0:
                    ax.set_ylabel("window size")
                if r == len(ks) - 1:
                    ax.set_xlabel("window start layer")
        cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
        cb.set_label(f"{metric} change vs. baseline (%)", color=TEXT2)
        cb.outline.set_visible(False)
        fig.suptitle(f"{model}: looping sweep on dev tasks, {metric} (blue = better; best cell labelled)",
                     x=0.01, ha="left", color=TEXT)
        fig.savefig(out_dir / f"loop_sweep_{metric}.png")
        plt.close(fig)


def fig_k_scaling(model: str, out_dir):
    f = RESULTS_DIR / model / "k_scaling_dev.csv"
    if not f.exists():
        return
    s = rel_summary(pd.read_csv(f))
    base = s[s["plan"] == "baseline"]
    s = s[s["plan"] != "baseline"].copy()
    s["window"] = s.apply(lambda r: f"layers {int(r['start'])}-{int(r['end'])}" if r["end"] > r["start"]
                          else f"layer {int(r['start'])}", axis=1)
    windows = list(dict.fromkeys(s["window"]))
    fig, axes = plt.subplots(2, len(windows), figsize=(4.6 * len(windows), 6), squeeze=False, sharex=True)
    for c, w in enumerate(windows):
        for r, metric in enumerate(["WQL", "MASE"]):
            ax = axes[r, c]
            for strat in ["naive", "euler"]:
                d = s[(s["window"] == w) & (s["strategy"] == strat)].sort_values("k")
                ks = np.concatenate([[1], d["k"].astype(int)])
                ys = np.concatenate([[0.0], pct(d[f"{metric}_rel"])])
                ax.plot(ks, ys, color=STRATEGY_COLOR[strat], marker="o", markersize=5, label=strat)
                ax.annotate(strat, (ks[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                            color=TEXT2, fontsize=9)
            ax.axhline(0, color=TEXT2, linewidth=1)
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
            ax.set_title(f"{w}: {metric}", loc="left")
            if c == 0:
                ax.set_ylabel("change vs. baseline (%)")
            if r == 1:
                ax.set_xlabel("loop count K")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(f"{model}: accuracy vs. loop count on dev tasks (lower is better)", x=0.01, ha="left",
                 color=TEXT)
    fig.savefig(out_dir / "k_scaling.png")
    plt.close(fig)
    del base


def fig_residuals(model: str, out_dir):
    f = RESULTS_DIR / model / "residual_traces_dev.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    singles = d[d["start"] == d["end"]]
    multi = d[d["start"] != d["end"]]
    layers = sorted(singles["start"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    ax = axes[0]
    for i, layer in enumerate(layers):
        g = singles[singles["start"] == layer]
        color = BLUE_RAMP[int(round(i * (len(BLUE_RAMP) - 1) / max(1, len(layers) - 1)))]
        ax.plot(g["iteration"], g["rel_residual"], color=color, linewidth=1.6)
        ax.annotate(f"L{layer}", (g["iteration"].iloc[-1], g["rel_residual"].iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT2)
    ax.set_title("single layers, lighter = earlier", loc="left")
    ax.set_xlabel("iteration")
    ax.set_ylabel("‖g(x) − x‖ / ‖x‖ (median token)")
    ax.set_yscale("log")
    ax = axes[1]
    for j, (w, g) in enumerate(multi.groupby("window", sort=False)):
        ax.plot(g["iteration"], g["rel_residual"], color=SERIES[j % 3], marker="o", markersize=4, label=w)
        ax.annotate(f"layers {w}", (g["iteration"].iloc[-1], g["rel_residual"].iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT2)
    ax.set_title("multi-layer windows", loc="left")
    ax.set_xlabel("iteration")
    ax.legend(loc="upper right")
    fig.suptitle(f"{model}: residual under naive looping (a falling curve means a fixed point is approached)",
                 x=0.01, ha="left", color=TEXT)
    fig.savefig(out_dir / "residual_traces.png")
    plt.close(fig)


def fig_holdout(model: str, out_dir):
    f_test = RESULTS_DIR / model / "holdout_test.csv"
    f_dev = RESULTS_DIR / model / "loop_sweep_dev.csv"
    if not f_test.exists():
        return
    t = rel_summary(pd.read_csv(f_test))
    t = t[t["plan"] != "baseline"]
    dev = rel_summary(pd.read_csv(f_dev)).set_index("plan") if f_dev.exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.9 + 0.42 * len(t)), sharey=True)
    y = np.arange(len(t))[::-1]
    for ax, metric in zip(axes, ["WQL", "MASE"]):
        if dev is not None:
            dv = [pct(dev.loc[p, f"{metric}_rel"]) if p in dev.index else np.nan for p in t["plan"]]
            ax.scatter(dv, y, s=60, color=SERIES[0], label="dev tasks (selection)", zorder=3,
                       edgecolor="white", linewidth=1.5)
        ax.scatter(pct(t[f"{metric}_rel"]), y, s=60, color=SERIES[1], label="test tasks (held out)", zorder=3,
                   edgecolor="white", linewidth=1.5)
        ax.axvline(0, color=TEXT2, linewidth=1)
        ax.set_title(metric, loc="left")
        ax.set_xlabel("change vs. baseline (%)")
    axes[0].set_yticks(y, t["plan"], fontsize=9)
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle(f"{model}: selected loop configurations on dev vs. held-out test tasks", x=0.01, ha="left",
                 color=TEXT)
    fig.savefig(out_dir / "holdout.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["chronos-2"])
    args = ap.parse_args()
    for model in args.models:
        out_dir = RESULTS_DIR / model / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in [fig_layer_edits, fig_sweep, fig_k_scaling, fig_residuals, fig_holdout]:
            fn(model, out_dir)
        print(f"figures -> {out_dir}")


if __name__ == "__main__":
    main()
