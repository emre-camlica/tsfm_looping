"""Small Chronos-2 models trained from scratch, with and without a looped middle block.

The models use Chronos-2's own architecture (encoder-only, T5-style layers, rotary positions,
16-step input patches, quantile output) at a small width and with random initial weights. All
three variants share the layout entry layer (0), middle block (layers 1..B), exit layer:

* ``shallow``: the middle block runs once (2 + B layers);
* ``looped``: the same 2 + B layers, with the middle block repeated K times (``looping.py``);
* ``deep``: 2 + B * k_max separate layers, the computation of the looped model at K = k_max with
  separate weights for every pass.

Training series are simulated fresh for every chunk of batches (``synthetic.py``), so no series is
seen twice, and evaluation reuses ``synth_eval`` on the fixed test suites with known ideal forecasts.
"""

from __future__ import annotations

import json
import math
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import synthetic as S
from .looping import Injection, LoopSpec, looped
from .models import resolve_device, sync
from .synth_eval import run_unit
from .train import CHECKPOINT_DIR, RESULTS_DIR

ARCHS = ("shallow", "looped", "deep")
TRAIN_MODES = ("random", "every_pass", "fixed")
PATCH = 16


@dataclass
class ScratchConfig:
    run: str
    arch: str = "deep"
    tasks: tuple[str, ...] = ("ar_p2", "ar_p4", "ar_p8", "ar_p16")  # training mix, names as in synthetic.py
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    block_layers: int = 2  # B: layers in the middle block
    k_max: int = 4  # looped: largest number of passes in training; deep: depth multiplier
    train_mode: str = "random"  # looped only: K ~ U{1..k_max}, loss after every pass, or K = k_max
    injection: bool = False  # looped only: write the block's input back from the second pass on
    init_factor: float = 1.0  # T5 initialisation scale (the Chronos-2 config's 0.05 stalls training from scratch)
    steps: int = 5000
    batch_size: int = 64
    lr: float = 1e-3
    warmup: int = 500
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    chunk: int = 4096  # series simulated at a time
    seed: int = 0
    device: str = "auto"
    log_every: int = 100

    def __post_init__(self):
        self.tasks = tuple(self.tasks)
        assert self.arch in ARCHS, self.arch
        assert self.train_mode in TRAIN_MODES, self.train_mode
        assert not self.injection or self.arch == "looped", "injection needs the looped architecture"
        assert self.d_model % self.n_heads == 0
        for t in self.tasks:
            parse_task(t)

    @property
    def n_layers(self) -> int:
        return 2 + self.block_layers * (self.k_max if self.arch == "deep" else 1)

    def spec(self, k: int) -> LoopSpec | None:
        """Loop plan for K passes through the middle block (None: the plain stack)."""
        if k == 1:
            return None
        assert self.arch == "looped", "only the looped architecture repeats its middle block"
        return LoopSpec(1, self.block_layers, k=k, strategy="naive")


def run_dirs(run: str) -> tuple[Path, Path]:
    return CHECKPOINT_DIR / "scratch" / run, RESULTS_DIR / "scratch" / run


# ----------------------------------------------------------------------------- data


def parse_task(name: str) -> tuple[str, float]:
    """'ar_p8' -> ('ar', 8.0), 'sines_k4' -> ('sines', 4.0), 'nonlinear_c0.5' -> ('nonlinear', 0.5)."""
    family, level = name.rsplit("_", 1)
    assert family in ("ar", "sines", "nonlinear") and level[0] in "pkc", name
    return family, float(level[1:])


def simulate(rng: np.random.Generator, name: str, n: int, length: int) -> np.ndarray:
    """[n, length] series of one synthetic task, from the same processes as the test suite."""
    family, level = parse_task(name)
    if family == "ar":
        return S.simulate_ar(rng, S.stable_ar_coefficients(rng, n, int(level)), length)
    if family == "sines":
        return S.simulate_sines(rng, n, int(level), length)[0]
    proc = S.NonlinearAR.sample(rng, n, level, sigma=S.NONLINEAR_NOISE)
    return proc.simulate(rng, length)


def batches(cfg: ScratchConfig, rng: np.random.Generator):
    """Endless (context [B, 1024], future [B, 64]) float32 batches; every series is new.

    Each series is divided by the standard deviation of its context, as in the test suite."""
    length = S.CONTEXT + S.HORIZON
    per_task = -(-cfg.chunk // len(cfg.tasks))
    while True:
        x = np.concatenate([simulate(rng, t, per_task, length) for t in cfg.tasks])
        x = x[rng.permutation(len(x))]
        x = (x / x[:, : S.CONTEXT].std(axis=1, keepdims=True)).astype(np.float32)
        for i in range(0, len(x) - cfg.batch_size + 1, cfg.batch_size):
            b = x[i : i + cfg.batch_size]
            yield b[:, : S.CONTEXT], b[:, S.CONTEXT :]


# ----------------------------------------------------------------------------- model


def build_pipeline(cfg: ScratchConfig, device: str = "cpu"):
    """A Chronos-2 pipeline with a randomly initialised model of the configured size."""
    from chronos.chronos2.config import Chronos2CoreConfig
    from chronos.chronos2.model import Chronos2Model
    from chronos.chronos2.pipeline import Chronos2Pipeline

    torch.manual_seed(cfg.seed)
    config = Chronos2CoreConfig(
        d_model=cfg.d_model,
        d_kv=cfg.d_model // cfg.n_heads,
        d_ff=cfg.d_ff,
        num_layers=cfg.n_layers,
        num_heads=cfg.n_heads,
        dropout_rate=0.0,  # fresh data at every step, nothing to regularise
        initializer_factor=cfg.init_factor,
        chronos_config=dict(
            context_length=S.CONTEXT,
            input_patch_size=PATCH,
            input_patch_stride=PATCH,
            output_patch_size=PATCH,
            quantiles=list(S.QUANTILE_LEVELS),
            use_reg_token=True,
            # no arcsinh scaling: the series are already standardised, and the inverse (sinh) would
            # turn any instability at untrained numbers of passes into overflowing forecasts
            use_arcsinh=False,
            max_output_patches=S.HORIZON // PATCH,
            time_encoding_scale=S.CONTEXT,
        ),
    )
    model = Chronos2Model(config)
    init_weights(model, cfg.init_factor)
    return Chronos2Pipeline(model.to(device))


def init_weights(model, factor: float = 1.0) -> None:
    """Chronos-2's intended (T5 / Mesh-TensorFlow) initialisation, applied explicitly.

    ``Chronos2Model._init_weights`` scales every weight by its fan-in, but with the installed
    transformers version those calls are skipped and every weight ends up N(0, factor^2), which
    multiplies activations by 10-20 per layer. Pretrained checkpoints are unaffected because their
    weights overwrite the initial ones. Attention scores are not divided by sqrt(d) in Chronos-2
    (as in T5), so the query projection carries that factor instead.
    """
    from chronos.chronos2.layers import MHA, MLP, Chronos2LayerNorm, ResidualBlock

    cfg = model.config
    covered = set()

    def normal(linear, std):
        torch.nn.init.normal_(linear.weight, mean=0.0, std=std)
        if linear.bias is not None:
            torch.nn.init.zeros_(linear.bias)
        covered.add(id(linear))

    with torch.no_grad():
        torch.nn.init.normal_(model.shared.weight, mean=0.0, std=factor)
        for m in model.modules():
            if isinstance(m, Chronos2LayerNorm):
                m.weight.fill_(factor)
            elif isinstance(m, MLP):
                normal(m.wi, factor * cfg.d_model ** -0.5)
                normal(m.wo, factor * cfg.d_ff ** -0.5)
            elif isinstance(m, MHA):
                normal(m.q, factor * (cfg.d_model * cfg.d_kv) ** -0.5)
                normal(m.k, factor * cfg.d_model ** -0.5)
                normal(m.v, factor * cfg.d_model ** -0.5)
                normal(m.o, factor * (cfg.num_heads * cfg.d_kv) ** -0.5)
            elif isinstance(m, ResidualBlock):
                for layer in (m.hidden_layer, m.residual_layer, m.output_layer):
                    normal(layer, factor * layer.weight.size(-1) ** -0.5)
    missed = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and id(m) not in covered]
    assert not missed, f"linear layers without initialisation: {missed}"


def count_parameters(pipe, injection: Injection | None = None) -> int:
    n = sum(p.numel() for p in pipe.model.parameters())
    return n + (sum(p.numel() for p in injection.parameters()) if injection is not None else 0)


# ----------------------------------------------------------------------------- training


def train(cfg: ScratchConfig) -> Path:
    """Train from scratch; saves ``checkpoints/scratch/<run>/model.pt`` and logs to ``results/scratch/<run>``."""
    device = resolve_device(cfg.device)
    ckpt_dir, log_dir = run_dirs(cfg.run)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    pipe = build_pipeline(cfg, device)
    model = pipe.model
    model.train()
    injection = Injection(cfg.d_model).to(device) if cfg.injection else None
    named = list(model.named_parameters())
    if injection is not None:
        named += [(f"injection.{n}", p) for n, p in injection.named_parameters()]
    params = [p for _, p in named]
    info = asdict(cfg) | {"device": device, "parameters": count_parameters(pipe, injection)}
    (log_dir / "config.json").write_text(json.dumps(info, indent=2))

    # no weight decay on normalisation weights, biases, the injection scale and the token embedding
    decay = [p for n, p in named if p.ndim >= 2 and not n.startswith("shared")]
    no_decay = [p for n, p in named if not (p.ndim >= 2 and not n.startswith("shared"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)

    def lr_factor(step: int) -> float:  # linear warm-up, then cosine decay to 0
        if step < cfg.warmup:
            return (step + 1) / cfg.warmup
        progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    stream = batches(cfg, np.random.default_rng([zlib.crc32(b"scratch"), cfg.seed]))
    k_rng = np.random.default_rng(cfg.seed + 10_000)
    group_ids = torch.arange(cfg.batch_size, device=device)
    every_pass = cfg.arch == "looped" and cfg.train_mode == "every_pass"
    weights = np.arange(1, cfg.k_max + 1) / np.arange(1, cfg.k_max + 1).sum()

    def loss_at(k: int, inputs: dict) -> torch.Tensor:
        plan = cfg.spec(k)
        with looped(pipe, plan, injection=injection if plan is not None else None):
            loss = model(**inputs).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step} (K={k})")
        return loss

    log: list[dict] = []
    t_start = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        ctx, fut = next(stream)
        inputs = dict(context=torch.from_numpy(ctx).to(device), group_ids=group_ids,
                      num_output_patches=S.HORIZON // PATCH, future_target=torch.from_numpy(fut).to(device))
        pass_losses: list[float] = []
        if every_pass:  # loss after every pass 1..k_max, later passes weighted more
            k = cfg.k_max
            for j, w in enumerate(weights, 1):
                loss = loss_at(j, inputs)
                (float(w) * loss).backward()
                pass_losses.append(float(loss.detach()))
            loss_value = float(np.dot(weights, pass_losses))
        else:
            if cfg.arch != "looped":
                k = 1
            elif cfg.train_mode == "random":
                k = int(k_rng.integers(1, cfg.k_max + 1))
            else:
                k = cfg.k_max
            loss = loss_at(k, inputs)
            loss.backward()
            loss_value = float(loss.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        log.append({"step": step, "k": k, "loss": loss_value, "grad_norm": float(grad_norm),
                    "lr": sched.get_last_lr()[0], **{f"loss_pass{j}": v for j, v in enumerate(pass_losses, 1)}})
        if step % cfg.log_every == 0 or step == cfg.steps:
            sync(device)
            recent = pd.DataFrame(log[-cfg.log_every:])
            if every_pass:
                detail = " ".join(f"pass{j}={recent[f'loss_pass{j}'].mean():.4f}" for j in range(1, cfg.k_max + 1))
            else:
                detail = " ".join(f"K{int(kk)}={v:.4f}" for kk, v in recent.groupby("k")["loss"].mean().items())
            elapsed = time.perf_counter() - t_start
            print(f"[{cfg.run}] step {step}/{cfg.steps}  loss {recent['loss'].mean():.4f}  ({detail})  "
                  f"{elapsed / step:.3f} s/step  {elapsed / 60:.1f} min", flush=True)
            pd.DataFrame(log).to_csv(log_dir / "train_log.csv", index=False)

    model.eval()
    path = ckpt_dir / "model.pt"
    torch.save({"model": model.state_dict(),
                "injection": injection.state_dict() if injection is not None else None,
                "config": json.loads(json.dumps(asdict(cfg)))}, path)
    return path


def load_scratch(run: str, device: str = "auto"):
    """Returns (pipe, injection or None, ScratchConfig) of a trained run."""
    device = resolve_device(device)
    state = torch.load(run_dirs(run)[0] / "model.pt", map_location=device, weights_only=True)
    cfg = ScratchConfig(**state["config"])
    pipe = build_pipeline(cfg, device)
    pipe.model.load_state_dict(state["model"])
    pipe.model.eval()
    injection = None
    if state["injection"] is not None:
        injection = Injection(cfg.d_model).to(device)
        injection.load_state_dict(state["injection"])
        injection.eval()
    return pipe, injection, cfg


def evaluate(run: str, tasks, root: Path, ks=(1,), batch_size: int = 256, device: str = "auto") -> None:
    """Per-series losses of a trained run on the given test tasks, with K passes for every K in ``ks``
    (looped runs only; other runs are evaluated once). Stored under ``<root>/scratch/<run>``."""
    pipe, injection, cfg = load_scratch(run, device)
    for k in ks if cfg.arch == "looped" else (1,):
        run_unit(root, pipe, tasks, cfg.spec(k), f"scratch/{run}", batch_size, cfg.n_layers, injection)
