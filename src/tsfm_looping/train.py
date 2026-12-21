"""Fine-tuning a Chronos-2 model with a looped block window, and its unlooped control.

Training data is the public Chronos training corpus (TSMixup + KernelSynth, "Chronos: Learning the
Language of Time Series"), which does not contain the Chronos Benchmark II (zero-shot) datasets, so
evaluation on that benchmark stays zero-shot. Batches come from Chronos-2's own training sampler
(``Chronos2Dataset`` in TRAIN mode: a random window per series, context up to ``context_length``).

A looped run draws the loop count K uniformly from {1, ..., k_max} at every step, so one set of
weights is trained to work at every depth and can be evaluated at K beyond k_max.

With ``deep_supervision`` every step instead runs the model with 1, 2, ..., k_max passes and adds the
losses with weights proportional to the pass number, so the output after every pass is trained and
later passes count more: the model is rewarded for improving its forecast with each pass.

``data="synthetic"`` replaces the corpus by the synthetic training series of
``synthetic.make_training_series`` (1-4 sine waves, nonlinear autoregression of strength 0-2).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import synthetic
from .looping import Injection, LoopSpec, looped
from .models import load_pipeline, resolve_device, sync

ROOT = Path(__file__).resolve().parents[2]
CORPUS_REPO = "autogluon/chronos_datasets"
CORPUS_DIR = ROOT / "data_cache" / "training_corpus_raw"
CORPUS_FILES = {
    "tsmixup": "training_corpus/tsmixup_10m/train-00000-of-00200.parquet",  # 50k series, length 128-2048
    "kernel_synth": "training_corpus/kernel_synth_1m/train-00000-of-00020.parquet",  # 50k series, length 1024
}
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def _corpus_file(key: str, retries: int = 8) -> Path:
    from huggingface_hub import hf_hub_download

    path = CORPUS_DIR / CORPUS_FILES[key]
    if path.exists():
        return path
    for attempt in range(retries):
        try:
            return Path(hf_hub_download(CORPUS_REPO, CORPUS_FILES[key], repo_type="dataset", local_dir=CORPUS_DIR))
        except Exception:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def load_training_corpus(n_tsmixup: int = 45_000, n_kernel_synth: int = 5_000, seed: int = 0) -> list[np.ndarray]:
    """Random subsets of one TSMixup and one KernelSynth shard (default 90/10 mix, as in Chronos)."""
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    for key, n in (("tsmixup", n_tsmixup), ("kernel_synth", n_kernel_synth)):
        if n <= 0:
            continue
        col = pq.read_table(_corpus_file(key), columns=["target"]).column("target")
        idx = rng.choice(len(col), size=min(n, len(col)), replace=False)
        out.extend(np.asarray(col[int(i)].as_py(), dtype=np.float32) for i in idx)
    order = rng.permutation(len(out))
    return [out[i] for i in order]


@dataclass
class TrainConfig:
    run: str
    model: str = "chronos-2-small"
    loop_start: int | None = None  # None: plain fine-tune (the control)
    loop_end: int | None = None
    k_max: int = 4  # looped runs draw K ~ U{1..k_max} per step
    injection: bool = False
    steps: int = 2000
    batch_size: int = 32
    lr: float = 1e-5  # pretrained weights
    lr_new: float = 1e-3  # new parameters (injection)
    warmup: int = 100
    context_length: int = 2048
    prediction_length: int = 64
    grad_clip: float = 1.0
    n_tsmixup: int = 45_000
    n_kernel_synth: int = 5_000
    data: str = "corpus"  # "corpus" (TSMixup + KernelSynth) or "synthetic"
    n_synthetic: int = 10_000  # series per synthetic family
    deep_supervision: bool = False  # loss after every pass 1..k_max (looped runs only)
    seed: int = 0
    device: str = "auto"
    log_every: int = 50

    @property
    def looped(self) -> bool:
        return self.loop_start is not None

    def spec(self, k: int) -> LoopSpec | None:
        if not self.looped or k == 1:
            return None
        return LoopSpec(self.loop_start, self.loop_end, k=k, strategy="naive")


def run_dirs(cfg_or_run: TrainConfig | str, model: str = "chronos-2-small") -> tuple[Path, Path]:
    run, model = (cfg_or_run.run, cfg_or_run.model) if isinstance(cfg_or_run, TrainConfig) else (cfg_or_run, model)
    return CHECKPOINT_DIR / model / run, RESULTS_DIR / model / "finetune" / run


def train(cfg: TrainConfig) -> Path:
    """Fine-tune and save ``checkpoints/<model>/<run>/model.pt``; logs go to ``results/<model>/finetune/<run>``."""
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    device = resolve_device(cfg.device)
    ckpt_dir, log_dir = run_dirs(cfg)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(asdict(cfg) | {"device": device}, indent=2))

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)  # Chronos2Dataset samples series and windows with np.random
    k_rng = np.random.default_rng(cfg.seed + 10_000)

    pipe = load_pipeline(cfg.model, device)
    model = pipe.model
    model.train()
    injection = Injection(model.config.d_model).to(device) if cfg.injection else None

    assert cfg.data in ("corpus", "synthetic"), cfg.data
    assert not cfg.deep_supervision or cfg.looped, "deep supervision needs a looped window"
    if cfg.data == "corpus":
        series = load_training_corpus(cfg.n_tsmixup, cfg.n_kernel_synth, seed=cfg.seed)
    else:
        series = synthetic.make_training_series(cfg.n_synthetic, seed=cfg.seed)
    dataset = Chronos2Dataset(
        inputs=series,
        context_length=cfg.context_length,
        prediction_length=cfg.prediction_length,
        batch_size=cfg.batch_size,
        output_patch_size=model.chronos_config.output_patch_size,
        min_past=cfg.prediction_length,
        mode=DatasetMode.TRAIN,
    )
    batches = iter(dataset)

    groups = [{"params": list(model.parameters()), "lr": cfg.lr}]
    if injection is not None:
        groups.append({"params": list(injection.parameters()), "lr": cfg.lr_new})
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)

    def lr_factor(step: int) -> float:  # linear warm-up, then linear decay to 0
        if step < cfg.warmup:
            return (step + 1) / cfg.warmup
        return max(0.0, (cfg.steps - step) / max(1, cfg.steps - cfg.warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    log: list[dict] = []
    t_start = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        batch = next(batches)
        inputs = dict(
            context=batch["context"].to(device),
            group_ids=batch["group_ids"].to(device),
            future_covariates=batch["future_covariates"].to(device),
            future_target=batch["future_target"].to(device),
            num_output_patches=batch["num_output_patches"],
        )
        if cfg.deep_supervision:  # every pass 1..k_max, weights proportional to the pass number
            k = cfg.k_max
            weights = np.arange(1, k + 1) / np.arange(1, k + 1).sum()
            pass_losses = []
            for j, w in enumerate(weights, 1):
                plan = cfg.spec(j)
                with looped(pipe, plan, injection=injection if plan is not None else None):
                    out_j = model(**inputs)
                if not torch.isfinite(out_j.loss):
                    raise FloatingPointError(f"non-finite loss at step {step} (pass {j})")
                (float(w) * out_j.loss).backward()  # accumulate gradients pass by pass to save memory
                pass_losses.append(float(out_j.loss.detach()))
            loss_value = float(np.dot(weights, pass_losses))
        else:
            k = int(k_rng.integers(1, cfg.k_max + 1)) if cfg.looped else 1
            plan = cfg.spec(k)
            with looped(pipe, plan, injection=injection if plan is not None else None):
                out = model(**inputs)
            if not torch.isfinite(out.loss):
                raise FloatingPointError(f"non-finite loss at step {step} (K={k})")
            out.loss.backward()
            loss_value = float(out.loss.detach())
            pass_losses = []
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        log.append({"step": step, "k": k, "loss": loss_value, "grad_norm": float(grad_norm),
                    "lr": sched.get_last_lr()[0], **{f"loss_pass{j}": v for j, v in enumerate(pass_losses, 1)}})
        if step % cfg.log_every == 0 or step == cfg.steps:
            sync(device)
            recent = pd.DataFrame(log[-cfg.log_every:])
            if cfg.deep_supervision:
                by_k = " ".join(f"pass{j}={recent[f'loss_pass{j}'].mean():.4f}" for j in range(1, cfg.k_max + 1))
            else:
                by_k = " ".join(f"K{int(kk)}={v:.4f}" for kk, v in recent.groupby("k")["loss"].mean().items())
            elapsed = time.perf_counter() - t_start
            print(f"[{cfg.run}] step {step}/{cfg.steps}  loss {recent['loss'].mean():.4f}  ({by_k})  "
                  f"{elapsed / step:.2f} s/step  {elapsed / 60:.1f} min", flush=True)
            pd.DataFrame(log).to_csv(log_dir / "train_log.csv", index=False)

    model.eval()
    path = ckpt_dir / "model.pt"
    torch.save({"model": model.state_dict(),
                "injection": injection.state_dict() if injection is not None else None,
                "config": asdict(cfg)}, path)
    return path


def load_finetuned(run: str, model: str = "chronos-2-small", device: str = "auto"):
    """Returns (pipe, injection or None, TrainConfig); run 'pretrained' gives the original weights."""
    device = resolve_device(device)
    pipe = load_pipeline(model, device)
    if run == "pretrained":
        return pipe, None, None
    state = torch.load(run_dirs(run, model)[0] / "model.pt", map_location=device, weights_only=True)
    pipe.model.load_state_dict(state["model"])
    pipe.model.eval()
    cfg = TrainConfig(**state["config"])
    injection = None
    if state["injection"] is not None:
        injection = Injection(pipe.model.config.d_model).to(device)
        injection.load_state_dict(state["injection"])
        injection.eval()
    return pipe, injection, cfg
