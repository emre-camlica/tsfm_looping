"""Evaluation data: fev task definitions, cached as NumPy arrays, optionally subsampled.

Each task is reduced to its first evaluation window: a list of past series, the ground-truth
horizon, and the metadata the metrics need. Series are subsampled deterministically so sweeps
over many loop configurations stay affordable on CPU.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data_cache"
BENCHMARK_DIR = ROOT / "benchmarks"


@dataclass
class EvalTask:
    name: str
    horizon: int
    seasonality: int
    quantile_levels: list[float]
    past: list[np.ndarray]  # N arrays of varying length
    future: np.ndarray  # [N, H]
    n_series_total: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def n_series(self) -> int:
        return len(self.past)


def load_task_configs(benchmark: str = "chronos_zeroshot") -> list[dict]:
    with open(BENCHMARK_DIR / f"{benchmark}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["tasks"]


def _task_name(cfg: dict) -> str:
    return cfg.get("task_name") or cfg.get("dataset_config") or Path(cfg["dataset_path"]).stem


def _build_ett(name: str) -> Path:
    """Rebuild a ``chronos_datasets_extra`` ETT config as parquet.

    That Hub repo is a loading script, which current ``datasets`` versions no longer run; this
    reproduces its generator: one record per region (1, 2) with every CSV column as a sequence.
    """
    import datasets
    import pandas as pd

    out = CACHE_DIR / "ext" / name / "data.parquet"
    if out.exists():
        return out
    records = []
    for region in [1, 2]:
        url = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}{region}.csv"
        df = pd.read_csv(url, parse_dates=["date"]).rename(columns={"date": "timestamp"})
        rec = {"id": f"{name}{region}", "timestamp": df["timestamp"].to_numpy(dtype="datetime64[ms]")}
        for col in df.columns.drop("timestamp"):
            rec[col] = df[col].to_numpy(dtype="float64")
        records.append(rec)
    out.parent.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_list(records).to_parquet(str(out))
    return out


def _localize(cfg: dict) -> dict:
    """Download a Hub dataset config's parquet files and point the task at the local copy.

    ``datasets.load_dataset`` on the large multi-config Chronos dataset repos can hang on flaky
    connections; ``snapshot_download`` of just the needed folder is fast and retried.
    """
    if cfg.get("dataset_config") is None or "://" in cfg["dataset_path"]:
        return cfg
    from huggingface_hub import snapshot_download

    config = cfg["dataset_config"]
    if cfg["dataset_path"] == "autogluon/chronos_datasets_extra" and config in ("ETTh", "ETTm"):
        out = dict(cfg)
        out.update(dataset_path=str(_build_ett(config)), dataset_config=None, task_name=_task_name(cfg))
        return out
    for attempt in range(5):
        try:
            local = snapshot_download(cfg["dataset_path"], repo_type="dataset", allow_patterns=[f"{config}/*"])
            break
        except Exception:  # noqa: BLE001 - network hiccups; retry a few times
            if attempt == 4:
                raise
    files = sorted((Path(local) / config).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files for {cfg['dataset_path']}/{config}")
    out = dict(cfg)
    out["dataset_path"] = str(files[0]) if len(files) == 1 else str(Path(local) / config / "*.parquet")
    out["dataset_config"] = None
    out["task_name"] = _task_name(cfg)
    return out


def load_eval_task(cfg: dict, max_series: int | None = None, seed: int = 0) -> EvalTask:
    """Load the first evaluation window of a fev task as arrays (cached on disk)."""
    name = _task_name(cfg)
    tag = "all" if max_series is None else f"n{max_series}_s{seed}"
    cache_file = CACHE_DIR / f"{name}__{tag}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    import fev

    task = fev.Task(**_localize(cfg))
    if task.is_multivariate:
        raise ValueError(f"{name}: only univariate tasks are supported")
    # num_proc=1: fev otherwise validates with a multiprocessing pool, which on Windows re-imports
    # the calling script in every worker.
    window = task.get_window(0, num_proc=1)
    past_ds, _ = window.get_input_data()
    truth_ds = window.get_ground_truth()
    target = task.target
    assert isinstance(target, str)

    past = [np.asarray(x, dtype=np.float32) for x in past_ds[target]]
    future = np.stack([np.asarray(x, dtype=np.float32) for x in truth_ds[target]])
    assert past_ds[task.id_column] == truth_ds[task.id_column], "id order mismatch"
    n_total = len(past)

    if max_series is not None and n_total > max_series:
        idx = np.sort(np.random.default_rng(seed).choice(n_total, size=max_series, replace=False))
        past = [past[i] for i in idx]
        future = future[idx]

    out = EvalTask(
        name=name,
        horizon=task.horizon,
        seasonality=task.seasonality,
        quantile_levels=list(task.quantile_levels),
        past=past,
        future=future,
        n_series_total=n_total,
    )
    CACHE_DIR.mkdir(exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump(out, f)
    return out


def split_task_names(benchmark: str = "chronos_zeroshot", split: str = "all") -> list[str]:
    """Task-level split: 'dev' = even positions in the benchmark file, 'test' = odd positions.

    Loop configurations are selected on 'dev' datasets and confirmed on unseen 'test' datasets,
    which is the generalization that matters for a zero-shot recipe.
    """
    names = [_task_name(c) for c in load_task_configs(benchmark)]
    if split == "all":
        return names
    if split == "dev":
        return names[0::2]
    if split == "test":
        return names[1::2]
    raise ValueError(split)


def apply_budget(task: EvalTask, max_points: int, context: int = 8192, min_series: int = 8) -> EvalTask:
    """Keep a prefix of the (already random) series subset so that sum(min(len, context)) <= max_points.

    Only tasks with very long series are affected (e.g. traffic, weather); it bounds the cost of a
    sweep over many loop configurations.
    """
    used = np.cumsum([min(len(x), context) for x in task.past])
    m = max(min_series, int(np.searchsorted(used, max_points, side="right")))
    if m >= task.n_series:
        return task
    return EvalTask(task.name, task.horizon, task.seasonality, task.quantile_levels, task.past[:m],
                    task.future[:m], task.n_series_total, dict(task.extra, budget=max_points))


def load_suite(
    benchmark: str = "chronos_zeroshot",
    max_series: int | None = 128,
    tasks: list[str] | None = None,
    split: str = "all",
    seed: int = 0,
    max_points: int | None = None,
) -> list[EvalTask]:
    wanted = set(tasks) if tasks is not None else set(split_task_names(benchmark, split))
    out = []
    for cfg in load_task_configs(benchmark):
        if _task_name(cfg) in wanted:
            t = load_eval_task(cfg, max_series=max_series, seed=seed)
            out.append(apply_budget(t, max_points) if max_points else t)
    return out
