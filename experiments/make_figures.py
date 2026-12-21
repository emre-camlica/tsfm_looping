"""Figures for the looping experiments (static PNGs in results/<model>/figures).

Figures carry panel titles only; the descriptions live in the captions of report/report.md.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm  # noqa: E402

from tsfm_looping.evaluate import summarize  # noqa: E402
from tsfm_looping.runner import RESULTS_DIR  # noqa: E402

# reference palette (dataviz skill): categorical slots in fixed order, text inks, diverging pair
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#8c8c8c"
BLUE_RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
             "#0e3d7e"]
DIVERGING = LinearSegmentedColormap.from_list(
    "bgr", ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f8c4c4", "#ec6a6a", "#b42d2e"]
)
STRATEGY_COLOR = {"naive": SERIES[0], "euler": SERIES[1], "rk_anchor": SERIES[2]}
STRATEGY_NAME = {"naive": "repeat", "euler": "small steps", "rk_anchor": "averaged"}  # names used in the report

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})


def pct(ratio):
    return 100.0 * (np.asarray(ratio, dtype=float) - 1.0)


def boot_ci(ratios, n=10000, seed=0):
    """95% bootstrap interval of the geometric mean of per-task ratios (resampling tasks)."""
    r = np.log(np.asarray(ratios, dtype=float))
    idx = np.random.default_rng(seed).integers(0, len(r), size=(n, len(r)))
    return np.exp(np.percentile(r[idx].mean(1), [2.5, 97.5]))


def rel_summary(df: pd.DataFrame) -> pd.DataFrame:
    s = summarize(df, df[df["plan"] == "baseline"])
    meta = df.drop_duplicates("plan").set_index("plan")
    cols = [c for c in ["start", "end", "k", "strategy", "mode", "path"] if c in meta.columns]
    return s.join(meta[cols], on="plan")


def nice_label(row) -> str:
    a, b = int(row["start"]), int(row["end"])
    layers = f"layer {a}" if a == b else f"layers {a}-{b}"
    return f"{STRATEGY_NAME[row['strategy']].capitalize()}, {layers}, K={int(row['k'])}"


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
        ax.set_ylabel("change vs. original model (%)")
        ax.set_title("Skip one layer" if kind == "skip" else "Run one layer twice", loc="left")
    axes[0].legend(loc="upper center", ncols=2)
    axes[1].set_xlabel("layer index")
    axes[1].set_xticks(range(n))
    fig.savefig(out_dir / "layer_edits.png")
    plt.close(fig)


def fig_sweep(model: str, out_dir, clip: float = 5.0):
    """One heatmap per strategy (rows: window size, columns: start layer); colours clipped at +-clip %."""
    f = RESULTS_DIR / model / "loop_sweep_dev.csv"
    if not f.exists():
        return
    s = rel_summary(pd.read_csv(f))
    s = s[s["plan"] != "baseline"].copy()
    s["size"] = (s["end"] - s["start"] + 1).astype(int)
    s["start"] = s["start"].astype(int)
    s["k"] = s["k"].astype(int)
    combos = list(dict.fromkeys(zip(s["strategy"], s["k"])))
    sizes = sorted(s["size"].unique())
    starts = sorted(s["start"].unique())
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-clip, vmax=clip)
    for metric in ["WQL", "MASE"]:
        fig, axes = plt.subplots(len(combos), 1, figsize=(8.2, 0.9 + 1.25 * len(combos) * len(sizes) / 3 * 1.6),
                                 squeeze=False, sharex=True)
        for ax, (strat, k) in zip(axes[:, 0], combos):
            grid = np.full((len(sizes), len(starts)), np.nan)
            d = s[(s["k"] == k) & (s["strategy"] == strat)]
            for _, row in d.iterrows():
                grid[sizes.index(row["size"]), starts.index(row["start"])] = pct(row[f"{metric}_rel"])
            ax.imshow(np.clip(grid, -clip, clip), cmap=DIVERGING, norm=norm, aspect="auto", origin="lower")
            ax.grid(False)
            for (i, j), v in np.ndenumerate(grid):
                if np.isfinite(v):
                    txt = f"{v:+.0f}" if abs(v) >= 10 else ("0.0" if abs(v) < 0.05 else f"{v:+.1f}")
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                            color="white" if abs(v) > 0.7 * clip else TEXT)
            ax.set_title(f"{STRATEGY_NAME[strat].capitalize()}, K={k}", loc="left", fontsize=10)
            ax.set_yticks(range(len(sizes)), sizes)
            ax.set_ylabel("window size")
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
        axes[-1, 0].set_xticks(range(len(starts)), starts)
        axes[-1, 0].set_xlabel("window start layer")
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=DIVERGING), ax=axes[:, 0], shrink=0.7, pad=0.02,
                          extend="both")
        cb.set_label(f"{metric} change vs. original model (%)", color=TEXT2)
        cb.outline.set_visible(False)
        fig.savefig(out_dir / f"loop_sweep_{metric}.png")
        plt.close(fig)


def fig_k_scaling(model: str, out_dir):
    f = RESULTS_DIR / model / "k_scaling_dev.csv"
    if not f.exists():
        return
    s = rel_summary(pd.read_csv(f))
    s = s[s["plan"] != "baseline"].copy()
    s["window"] = s.apply(lambda r: f"layers {int(r['start'])}-{int(r['end'])}" if r["end"] > r["start"]
                          else f"layer {int(r['start'])}", axis=1)
    windows = list(dict.fromkeys(s["window"]))
    fig, axes = plt.subplots(2, len(windows), figsize=(4.6 * len(windows), 6), squeeze=False, sharex=True)
    for c, w in enumerate(windows):
        for r, metric in enumerate(["WQL", "MASE"]):
            ax = axes[r, c]
            ks_all = []
            for strat in ["naive", "euler"]:
                d = s[(s["window"] == w) & (s["strategy"] == strat)].sort_values("k")
                ks = np.concatenate([[1], d["k"].astype(int)])
                ks_all.extend(ks)
                ys = np.concatenate([[0.0], pct(d[f"{metric}_rel"])])
                ax.plot(ks, ys, color=STRATEGY_COLOR[strat], marker="o", markersize=5)
                ax.annotate(STRATEGY_NAME[strat], (ks[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", color=TEXT2, fontsize=9)
            ax.axhline(0, color=TEXT2, linewidth=1)
            ax.set_xscale("log", base=2)
            ticks = sorted(set(ks_all))
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.set_xlim(0.85, max(ticks) * 1.5)
            ax.set_title(f"{w}: {metric}", loc="left")
            if c == 0:
                ax.set_ylabel("change vs. original model (%)")
            if r == 1:
                ax.set_xlabel("number of passes K")
    fig.savefig(out_dir / "k_scaling.png")
    plt.close(fig)


def fig_residuals(model: str, out_dir):
    f = RESULTS_DIR / model / "residual_traces_dev.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    singles = d[d["start"] == d["end"]]
    multi = d[d["start"] != d["end"]]
    layers = sorted(singles["start"].unique())
    colors = [BLUE_RAMP[int(round(i * (len(BLUE_RAMP) - 1) / max(1, len(layers) - 1)))] for i in range(len(layers))]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    ax = axes[0]
    for layer, color in zip(layers, colors):
        g = singles[singles["start"] == layer]
        ax.plot(g["iteration"], g["rel_residual"], color=color, linewidth=1.6)
    ax.set_title("single layers", loc="left")
    ax.set_xlabel("pass")
    ax.set_ylabel("change per pass, ‖g(x) − x‖ / ‖x‖")
    ax.set_yscale("log")
    cmap = ListedColormap(colors)
    cb = fig.colorbar(ScalarMappable(norm=BoundaryNorm(np.arange(len(layers) + 1) - 0.5, len(layers)), cmap=cmap),
                      ax=ax, pad=0.02, ticks=layers)
    cb.set_label("layer index", color=TEXT2)
    cb.outline.set_visible(False)
    ax = axes[1]
    for j, (w, g) in enumerate(multi.groupby("window", sort=False)):
        a, b = map(int, w.strip("[]").split("-"))
        name = "all 12 layers" if (a, b) == (0, 11) else f"layers {a}-{b}"
        ax.plot(g["iteration"], g["rel_residual"], color=SERIES[j % 3], marker="o", markersize=4, label=name)
    ax.set_title("multi-layer windows", loc="left")
    ax.set_xlabel("pass")
    ax.legend(loc="upper right")
    for a_ in axes:
        a_.set_xticks([1, 4, 8, 12, 16])
    fig.savefig(out_dir / "residual_traces.png")
    plt.close(fig)


def fig_holdout(model: str, out_dir):
    f_test = RESULTS_DIR / model / "holdout_test.csv"
    f_dev = RESULTS_DIR / model / "loop_sweep_dev.csv"
    if not f_test.exists():
        return
    raw = pd.read_csv(f_test)
    base = raw[raw["plan"] == "baseline"].set_index("task")
    t = rel_summary(raw)
    t = t[t["plan"] != "baseline"].reset_index(drop=True)
    dev = rel_summary(pd.read_csv(f_dev)).set_index("plan") if f_dev.exists() else None
    # exp05 adds the paper recipe (RK-anchor on the middle four layers) in front of the dev-selected ones
    is_paper = (t["strategy"] == "rk_anchor") & (t["end"] - t["start"] == 3)
    labels = [nice_label(r) + ("  (recipe of Chen et al.)" if p else "") for (_, r), p in zip(t.iterrows(), is_paper)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.9 + 0.45 * len(t)), sharey=True)
    y = np.arange(len(t))[::-1]
    for ax, metric in zip(axes, ["WQL", "MASE"]):
        for yi, plan in zip(y, t["plan"]):
            g = raw[raw["plan"] == plan].set_index("task")
            lo, hi = boot_ci(g[metric] / base.loc[g.index, metric])
            ax.plot(pct([lo, hi]), [yi - 0.12, yi - 0.12], color=SERIES[1], linewidth=1.5, alpha=0.7)
        if dev is not None:
            dv = [pct(dev.loc[p, f"{metric}_rel"]) if p in dev.index else np.nan for p in t["plan"]]
            ax.scatter(dv, y + 0.12, s=50, color=SERIES[0], label="dev tasks (used for selection)", zorder=3,
                       edgecolor="white", linewidth=1.5)
        ax.scatter(pct(t[f"{metric}_rel"]), y - 0.12, s=50, color=SERIES[1],
                   label="test tasks, 95% CI", zorder=3, edgecolor="white", linewidth=1.5)
        ax.axvline(0, color=TEXT2, linewidth=1)
        ax.set_title(metric, loc="left")
        ax.set_xlabel("change vs. original model (%)")
    axes[0].set_yticks(y, labels, fontsize=9)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncols=2, bbox_to_anchor=(0.55, 1.07))
    fig.savefig(out_dir / "holdout.png")
    plt.close(fig)


FINETUNE_RUNS = [  # (run, label, colour, line style)
    ("pretrained", "pretrained, no fine-tuning", NEUTRAL, "-"),
    ("control_s0", "plain fine-tune, seed 0", SERIES[0], "-"),
    ("control_s1", "plain fine-tune, seed 1", SERIES[0], "--"),
    ("loop23_s0", "looped fine-tune, seed 0", SERIES[1], "-"),
    ("loop23_s1", "looped fine-tune, seed 1", SERIES[1], "--"),
    ("loop23_inject_s0", "looped + input injection, seed 0", SERIES[2], "-"),
]


def fig_finetune(model: str, out_dir, k_train_max: int = 4):
    f = RESULTS_DIR / model / "finetune" / "eval.csv"
    if not f.exists():
        return
    ev = pd.read_csv(f)
    ks = sorted(ev["k_eval"].unique())

    def rel(run, k, seed, metric):
        a = ev[(ev.run == run) & (ev.k_eval == k) & (ev.sample_seed == seed)].set_index("task")
        b = ev[(ev.run == "pretrained") & (ev.k_eval == 1) & (ev.sample_seed == seed)].set_index("task")
        r = np.log(a[metric] / b.loc[a.index, metric])
        return float(np.exp(r.mean()))

    seeds = sorted(ev["sample_seed"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
    for ax, metric in zip(axes, ["WQL", "MASE"]):
        ax.axvspan(k_train_max + 0.5, max(ks) + 0.5, color="#f4f4f4", zorder=0)
        ax.text(k_train_max + 0.6, 0.98, "K not seen\nin training", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color=TEXT2)
        for run, label, color, ls in FINETUNE_RUNS:
            if run not in set(ev["run"]):
                continue
            per_seed = np.array([[rel(run, k, s, metric) for k in ks] for s in seeds])
            mean = pct(per_seed.mean(0))
            ax.fill_between(ks, pct(per_seed.min(0)), pct(per_seed.max(0)), color=color, alpha=0.12, linewidth=0)
            ax.plot(ks, mean, color=color, linestyle=ls, marker="o", markersize=4, label=label)
        ax.axhline(0, color=TEXT2, linewidth=1)
        ax.set_xticks(ks)
        ax.set_xlim(min(ks) - 0.3, max(ks) + 0.5)
        ax.set_title(metric, loc="left")
        ax.set_xlabel("passes through layers 2-3 at test time (K)")
    axes[0].set_ylabel("change vs. pretrained model at K=1 (%)")
    handles, names = axes[0].get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5] if len(handles) == 6 else list(range(len(handles)))  # rows: baselines, looped
    fig.legend([handles[i] for i in order], [names[i] for i in order], loc="upper center", ncols=3,
               bbox_to_anchor=(0.5, 1.1), fontsize=9)
    fig.savefig(out_dir / "finetune_k.png")
    plt.close(fig)


SYNTH_RUNS = [  # (source prefix in results/synthetic/summary.csv, label, colour)
    ("chronos-2-small", "pretrained, no fine-tuning", NEUTRAL),
    ("chronos-2-small/syn_plain", "plain fine-tune", SERIES[0]),
    ("chronos-2-small/syn_loop", "looped, random number of passes", SERIES[1]),
    ("chronos-2-small/syn_deep", "looped, loss after every pass", SERIES[2]),
]
SYNTH_PANELS = [("sines_k4", "4 sine waves"), ("sines_k8", "8 sine waves (not seen in training)"),
                ("nonlinear_c8", "nonlinear, strength 8 (not seen in training)"),
                ("ar_p32", "autoregression, order 32 (not seen in training)")]


def fig_synthetic(k_train_max: int = 4):
    """Gap to the ideal forecast versus the number of passes, Chronos-2-small fine-tuned on synthetic series."""
    f = RESULTS_DIR / "synthetic" / "summary.csv"
    if not f.exists():
        return
    s = pd.read_csv(f)
    ks = list(range(1, 7))
    plan = {1: "baseline", **{k: f"naive[2-3]x{k}" for k in ks[1:]}}

    def gaps(source, task):
        d = s[(s.source == source) & (s.task == task)].set_index("plan")
        return np.array([pct(d.loc[plan[k], "vs_ideal"]) for k in ks])

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    for ax, (task, title) in zip(axes.flat, SYNTH_PANELS):
        curves = {}
        for prefix, label, color in SYNTH_RUNS:
            sources = [prefix] if prefix == "chronos-2-small" else [f"{prefix}_s{seed}" for seed in (0, 1)]
            curves[label] = (np.array([gaps(src, task) for src in sources]), color)
        # y range: from zero to just above the looped models and the untrained model at K=1; the other
        # curves leave the panel at the top (described in the caption)
        top = max(max(c[0].max() for lab, c in curves.items() if lab.startswith("looped")),
                  curves["pretrained, no fine-tuning"][0][:, 0].max()) * 1.18
        ax.axvspan(k_train_max + 0.5, max(ks) + 0.5, color="#f4f4f4", zorder=0)
        for label, (per_seed, color) in curves.items():
            if len(per_seed) > 1:
                ax.fill_between(ks, per_seed.min(0), per_seed.max(0), color=color, alpha=0.15, linewidth=0)
            ax.plot(ks, per_seed.mean(0), color=color, marker="o", markersize=4, label=label)
        ax.set_ylim(0, top)
        ax.set_xlim(min(ks) - 0.3, max(ks) + 0.5)
        ax.set_xticks(ks)
        ax.set_title(title, loc="left", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("gap to ideal forecast (%)")
    for ax in axes[1]:
        ax.set_xlabel("passes through layers 2-3 at test time (K)")
    axes[0, 0].text(k_train_max + 0.6, 0.98, "K not used\nin training", transform=axes[0, 0].get_xaxis_transform(),
                    va="top", fontsize=8, color=TEXT2)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.9, hspace=0.25)
    fig.legend(handles, names, loc="upper center", ncols=4, bbox_to_anchor=(0.5, 0.985), fontsize=9)
    out_dir = RESULTS_DIR / "synthetic" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "passes.png")
    plt.close(fig)
    print(f"figures -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["chronos-2", "chronos-2-small"])
    args = ap.parse_args()
    for model in args.models:
        out_dir = RESULTS_DIR / model / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in [fig_layer_edits, fig_sweep, fig_k_scaling, fig_residuals, fig_holdout, fig_finetune]:
            fn(model, out_dir)
        print(f"figures -> {out_dir}")
    fig_synthetic()


if __name__ == "__main__":
    main()
