# Looping time-series foundation models

Experiments on **looping**, i.e. re-applying a block of transformer layers several times, in
pretrained time-series foundation models (TSFMs), starting with
[Chronos](https://github.com/amazon-science/chronos-forecasting).

The question comes from the LLM literature (see [papers/](papers/README.md)): can a frozen TSFM
forecast better if part of its layer stack is iterated at inference time, and what changes when
looping is trained in?

**Results so far** (full write-up in [report/report.md](report/report.md)): on Chronos-2 and the
27 zero-shot tasks of Chronos Benchmark II, repeated windows of layers converge to a fixed point,
but forecasts get worse as they do. Applying the update in small steps (`euler`, `rk_anchor`) keeps
forecasts nearly unchanged, and no configuration kept a reliable gain on datasets not used to choose
it. Fine-tuning Chronos-2-small with a repeated window makes extra passes nearly harmless but not
useful.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+. Everything runs on CPU; a GPU only
makes it faster.

```bash
uv sync                                   # creates .venv with chronos-forecasting 3.x, fev, torch
uv run pytest tests                       # checks that the looping wrapper is exact for K=1
uv run python experiments/prepare_data.py # downloads and caches Chronos Benchmark II
```

If Hugging Face downloads stall on your network, set `HF_HUB_DISABLE_XET=1`.

**Intel GPU (Arc / Xe), optional.** PyTorch's Intel build lives in a second environment so the
default one stays CPU-only:

```bash
uv venv .venv-xpu --python 3.12
uv pip install --python .venv-xpu/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/xpu
uv pip install --python .venv-xpu/Scripts/python.exe -e . pytest
.venv-xpu/Scripts/python.exe experiments/exp06_looped_finetune.py   # device "auto" picks the GPU
```

Importing `tsfm_looping` sets `TORCH_DISABLE_NATIVE_JIT=1`: torch 2.16 otherwise sends a few ops
through Triton, which needs a C compiler on Windows. Scripts import `tsfm_looping` before `torch`.
On an Arc 140T, a Chronos-2-small training step (batch 32, context 2048) takes about 0.5 s
versus 3.1 s on the CPU, and forecasts match the CPU to about 1e-7.

## How looping is implemented

`src/tsfm_looping/looping.py` swaps the encoder's `ModuleList` of blocks for one that shares
the same weights, so no model code is changed and the original stack is restored afterwards:

```python
from tsfm_looping.models import load_pipeline
from tsfm_looping.looping import LoopSpec, Path, looped

pipe = load_pipeline("chronos-2")
with looped(pipe, LoopSpec(start=4, end=7, k=3, strategy="rk_anchor", beta=0.5)):
    quantiles, mean = pipe.predict_quantiles(context, prediction_length=24)

with looped(pipe, Path((0, 1, 2, 3, 4, 4, 5, 6, 8, 9, 10, 11))):  # repeat layer 4, skip layer 7
    ...
```

With `g` the window `[start, end]` and `F(x) = g(x) − x` its residual, the strategies are
(following *Training-Free Looped Transformers*):

| strategy | update | meaning |
|---|---|---|
| `naive` | `x ← g(x)`, K times | plain repetition; each pass applies the full update (classic looped transformer) |
| `euler` | `x ← x + F(x)/K`, K times | small steps; each pass applies 1/K of the update, so K passes cover one normal pass |
| `rk_anchor` | `β·g(x₀) + (1−β)·Euler_K(x₀)` | averaged; mixes the small-step result with the normal output (the paper's recipe) |
| `heun` | K Heun (RK2) steps of size 1/K | second-order integrator, 2K evaluations |
| `scaled` | `x₀ + α·F(x₀)` | control: changes the update size without extra compute |

`mode="layer"` iterates each layer of the window separately instead of the whole window.
`Path` gives an explicit layer order for Dr.LLM-style skip / repeat edits.

Supported models (`src/tsfm_looping/models.py`): Chronos-2 (`chronos-2`, `chronos-2-small`),
Chronos-3 (`chronos-3-tiny/mini/small`), Chronos-Bolt (`chronos-bolt-small/base`; the encoder is
looped).

## Evaluation protocol

* **Benchmark**: Chronos Benchmark II (27 univariate zero-shot tasks, task definitions from
  [fev](https://github.com/autogluon/fev)), metrics from fev: **MASE** on the median and
  **WQL** on quantiles 0.1–0.9.
* **Aggregation**: geometric mean over tasks of (looped metric / unlooped metric). Below 1 means
  looping helps.
* **Dev / test split by dataset**: even-numbered tasks in `benchmarks/chronos_zeroshot.yaml`
  (14) are used to choose loop configurations; odd-numbered tasks (13) are only used to re-test
  the chosen ones. A recipe that only works on the datasets it was tuned on is not useful
  zero-shot.
* **Cost control on CPU**: a fixed random subset of series per task, and for tasks with very
  long series a prefix of that subset limited by a total number of context points
  (`--max-series`, `--max-points`). All configurations are compared on the same series.

## Experiments

| script | what it does |
|---|---|
| `exp01_baselines.py` | unlooped Chronos models vs. seasonal naive (pipeline sanity check) |
| `exp02_layer_edits.py` | skip or repeat each single layer (Dr.LLM-style edit map) |
| `exp03_loop_sweep.py` | window size × position × strategy × K on dev tasks |
| `exp04_fixed_point.py` | residual ‖g(x)−x‖/‖x‖ under repeated looping; accuracy vs. K |
| `exp05_holdout.py` | re-test the best dev configurations and the paper's fixed recipe on test tasks |
| `exp06_looped_finetune.py` | fine-tune Chronos-2-small with a looped window (K ~ U{1..4}), with and without input injection, against a plain fine-tune control |
| `exp07_finetune_eval.py` | evaluate those models at K = 1–6 on all 27 tasks and two series samples |
| `make_figures.py` | figures in `results/<model>/figures/` |

Every script appends one row per (configuration, task) to a CSV in `results/` and skips
configurations that are already there, so interrupted runs resume.
