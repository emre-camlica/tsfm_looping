"""Inference-time looping of a frozen transformer block stack.

Two kinds of plans are supported:

* ``LoopSpec``: re-apply a contiguous window of blocks ``[start, end]`` with an iteration
  strategy, in block mode (iterate the whole window) or layer mode (iterate each layer).
  Strategies follow "Training-Free Looped Transformers" (Chen et al., 2026): a pre-norm block is
  one forward-Euler step ``x + F(x)`` of a residual ODE, so looping can either run the ODE further
  (``naive``) or refine the same ``t = 1`` endpoint with damped sub-steps (``euler``, ``rk_anchor``,
  ``heun``).
* ``Path``: an explicit execution order of block indices, e.g. ``[0, 1, 2, 2, 3, 5, ...]``, which
  covers the skip / execute / repeat decisions of Dr.LLM (Heakl et al., 2026).

Both are applied with the ``looped(pipe, plan)`` context manager, which swaps the encoder's
``ModuleList`` for one that shares the same weights and restores it on exit.

For trained looping, a naive block-mode loop can also take an ``Injection`` module that writes the
window's input back into every later iteration (Huginn-style input injection, "Towards Looped
Models Done Right, Part I").
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

from .models import StackInfo, get_stack

STRATEGIES = ("naive", "euler", "rk_anchor", "heun", "scaled")


@dataclass(frozen=True)
class LoopSpec:
    start: int
    end: int  # inclusive
    k: int = 2  # iterations / sub-steps
    strategy: str = "naive"
    mode: str = "block"  # "block" | "layer"
    beta: float = 0.5  # anchor weight for rk_anchor: beta * g(x0) + (1 - beta) * Euler^K(x0)
    alpha: float = 1.0  # residual scale for "scaled": x0 + alpha * F(x0) (one evaluation)

    def __post_init__(self):
        assert self.strategy in STRATEGIES, self.strategy
        assert self.mode in ("block", "layer"), self.mode
        assert self.start <= self.end and self.k >= 1

    @property
    def label(self) -> str:
        s = f"{self.strategy}[{self.start}-{self.end}]x{self.k}"
        if self.mode == "layer":
            s += "/layer"
        if self.strategy == "rk_anchor":
            s += f"/b{self.beta:g}"
        if self.strategy == "scaled":
            s = f"scaled[{self.start}-{self.end}]a{self.alpha:g}"
        return s

    @property
    def window_evals(self) -> int:
        """Number of window evaluations g(.) per forward pass (1 for the unlooped model)."""
        if self.strategy == "heun":
            return 2 * self.k
        if self.strategy == "scaled":
            return 1
        return self.k


@dataclass(frozen=True)
class Path:
    order: tuple[int, ...]

    @property
    def label(self) -> str:
        return "path:" + ",".join(map(str, self.order))


Plan = LoopSpec | Path | None


# ----------------------------------------------------------------------------- integration


def integrate(g: Callable[[torch.Tensor], torch.Tensor], x0: torch.Tensor, spec: LoopSpec) -> torch.Tensor:
    k = spec.k
    if spec.strategy == "naive":  # x <- g(x), K times: Euler with h=1 up to t=K
        x = x0
        for _ in range(k):
            x = g(x)
        return x
    if spec.strategy == "euler":  # K damped sub-steps of size 1/K: Euler up to t=1
        x = x0
        for _ in range(k):
            x = x + (g(x) - x) / k
        return x
    if spec.strategy == "rk_anchor":  # beta * g(x0) + (1 - beta) * Euler^K(x0), first eval shared
        gx0 = g(x0)
        x = x0 + (gx0 - x0) / k
        for _ in range(k - 1):
            x = x + (g(x) - x) / k
        return spec.beta * gx0 + (1.0 - spec.beta) * x
    if spec.strategy == "heun":  # K Heun (RK2) steps of size 1/K
        h = 1.0 / k
        x = x0
        for _ in range(k):
            f1 = g(x) - x
            xp = x + h * f1
            f2 = g(xp) - xp
            x = x + 0.5 * h * (f1 + f2)
        return x
    if spec.strategy == "scaled":  # control: rescale the window residual, no extra compute
        return x0 + spec.alpha * (g(x0) - x0)
    raise ValueError(spec.strategy)


# ----------------------------------------------------------------------------- block plumbing


def _hidden(out):
    if isinstance(out, torch.Tensor):
        return out
    return out[0]  # tuple or transformers ModelOutput


def _with_hidden(out, x: torch.Tensor):
    if isinstance(out, torch.Tensor):
        return x
    if isinstance(out, tuple):
        return (x, *out[1:])
    fields = dict(out.items())
    first = next(iter(fields))
    fields[first] = x
    return type(out)(**fields)


def _rel_residual(x: torch.Tensor, gx: torch.Tensor) -> float:
    """Median over tokens of ||g(x) - x|| / ||x|| (hidden dim last)."""
    num = torch.linalg.vector_norm((gx - x).float(), dim=-1)
    den = torch.linalg.vector_norm(x.float(), dim=-1).clamp_min(1e-6)
    return float(torch.median(num / den))


class Injection(nn.Module):
    """Input write for iterations 2..K of a naive loop: z <- z + delta * W_in(e).

    ``e`` is the window's input (the output of the blocks before it, i.e. the "prelude").
    This is the Huginn-style write ``alpha * z + delta * W_in e`` from "Towards Looped Models
    Done Right, Part I" with alpha fixed to 1, so the pretrained residual stream keeps its scale.
    ``delta`` starts at zero and ``W_in`` at the identity: an untrained Injection is exact naive
    looping, and K = 1 is always the unlooped model because the first iteration gets no write.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.w_in = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.w_in.weight)
        self.delta = nn.Parameter(torch.zeros(d_model))

    def forward(self, z: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return z + self.delta * self.w_in(e)


class LoopedWindow(nn.Module):
    """Stands in for blocks[start..end] inside the stack; calls them with the stack's arguments."""

    def __init__(self, blocks: list[nn.Module], spec: LoopSpec, record: bool = False,
                 injection: Injection | None = None):
        super().__init__()
        if injection is not None:
            assert spec.strategy == "naive" and spec.mode == "block", "injection needs a naive block loop"
        self.blocks = nn.ModuleList(blocks)
        self.spec = spec
        self.record = record
        self.injection = injection
        self.traces: list[list[float]] = []  # one list of per-evaluation residuals per forward

    def forward(self, hidden_states, *args, **kwargs):
        last: dict = {}
        trace: list[float] = []

        def g(x):
            out = None
            y = x
            for blk in self.blocks:
                out = blk(y, *args, **kwargs)
                y = _hidden(out)
            last["out"] = out
            if self.record:
                trace.append(_rel_residual(x, y))
            return y

        if self.injection is None:
            y = integrate(g, hidden_states, self.spec)
        else:
            y = g(hidden_states)
            for _ in range(self.spec.k - 1):
                y = g(self.injection(y, hidden_states))
        if self.record:
            self.traces.append(trace)
        return _with_hidden(last["out"], y)


def build_blocks(stack: StackInfo, plan: Plan, record: bool = False,
                 injection: Injection | None = None) -> nn.ModuleList:
    blocks = list(stack.blocks)
    n = len(blocks)
    if plan is None:
        return nn.ModuleList(blocks)
    if isinstance(plan, Path):
        assert injection is None, "injection needs a LoopSpec"
        order = plan.order
        assert all(0 <= i < n for i in order)
        if stack.max_end < n - 1:  # e.g. Chronos-3: the last block must stay last and appear once
            assert order[-1] == n - 1 and order.count(n - 1) == 1, "path must end with the last block"
        if stack.min_start > 0:  # e.g. Chronos-Bolt: block 0 must stay first and appear once
            assert order[0] == 0 and order.count(0) == 1, "path must start with block 0"
        return nn.ModuleList([blocks[i] for i in order])
    spec = plan
    assert stack.min_start <= spec.start and spec.end <= stack.max_end, (
        f"window [{spec.start}, {spec.end}] outside allowed range [{stack.min_start}, {stack.max_end}]"
    )
    pre, window, post = blocks[: spec.start], blocks[spec.start : spec.end + 1], blocks[spec.end + 1 :]
    if spec.mode == "block":
        mid = [LoopedWindow(window, spec, record, injection)]
    else:
        assert injection is None, "injection needs block mode"
        mid = [LoopedWindow([b], spec, record) for b in window]
    return nn.ModuleList(pre + mid + post)


@contextmanager
def looped(pipe, plan: Plan, record: bool = False, injection: Injection | None = None):
    """Temporarily run ``pipe`` with the given loop plan. Yields the list of LoopedWindow modules.

    ``injection`` (naive block loops only) is a persistent module owned by the caller, so its
    parameters can be trained and saved across calls.
    """
    stack = get_stack(pipe)
    original = stack.blocks
    new = build_blocks(stack, plan, record, injection)
    setattr(stack.owner, stack.attr, new)
    try:
        yield [m for m in new if isinstance(m, LoopedWindow)]
    finally:
        setattr(stack.owner, stack.attr, original)


def plan_label(plan: Plan) -> str:
    return "baseline" if plan is None else plan.label


def plan_fields(plan: Plan) -> dict:
    """Plan parameters as flat columns for result tables (same keys for every plan type)."""
    out = {"start": None, "end": None, "k": None, "strategy": "baseline", "mode": None,
           "beta": None, "alpha": None, "path": None}
    if isinstance(plan, LoopSpec):
        out.update(start=plan.start, end=plan.end, k=plan.k, strategy=plan.strategy,
                   mode=plan.mode, beta=plan.beta, alpha=plan.alpha)
    elif isinstance(plan, Path):
        out.update(strategy="path", path=" ".join(map(str, plan.order)))
    return out


def spec_from_row(row) -> LoopSpec:
    return LoopSpec(int(row["start"]), int(row["end"]), k=int(row["k"]), strategy=row["strategy"],
                    mode=row["mode"], beta=float(row["beta"]), alpha=float(row["alpha"]))


def plan_cost(plan: Plan, num_layers: int) -> float:
    """Block applications per forward pass relative to the unlooped model."""
    if plan is None:
        return 1.0
    if isinstance(plan, Path):
        return len(plan.order) / num_layers
    n_win = plan.end - plan.start + 1
    return (num_layers - n_win + n_win * plan.window_evals) / num_layers
