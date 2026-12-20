"""Loading Chronos pipelines and locating the transformer block stack that gets looped."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

MODEL_IDS = {
    # Chronos-2: encoder-only, group attention, 21 quantiles
    "chronos-2": "amazon/chronos-2",  # 120M, 12 layers, d=768
    "chronos-2-small": "autogluon/chronos-2-small",  # 28M, 6 layers, d=512
    # Chronos-3: encoder-only, 103 quantiles, 32k context (released Nov 2026)
    "chronos-3-tiny": "amazon/chronos-3-tiny",  # 25M, 4 layers
    "chronos-3-mini": "amazon/chronos-3-mini",  # 46M, 6 layers
    "chronos-3-small": "amazon/chronos-3-small",  # 156M, 12 layers
    # Chronos-Bolt: T5 encoder-decoder, the encoder stack is looped
    "chronos-bolt-small": "amazon/chronos-bolt-small",  # 48M, 6+6 layers
    "chronos-bolt-base": "amazon/chronos-bolt-base",  # 205M, 12+12 layers
}


@dataclass
class StackInfo:
    """Where the loopable block stack lives and which indices may be inside a loop window."""

    owner: nn.Module  # module holding the ModuleList as attribute `attr`
    attr: str
    num_layers: int
    min_start: int  # first index allowed in a window
    max_end: int  # last index allowed in a window

    @property
    def blocks(self) -> nn.ModuleList:
        return getattr(self.owner, self.attr)


def download(name: str, retries: int = 8) -> str:
    """Local snapshot path of a model, downloading it with retries (connections can drop)."""
    import time

    from huggingface_hub import snapshot_download

    model_id = MODEL_IDS.get(name, name)
    for attempt in range(retries):
        try:
            return snapshot_download(model_id)
        except Exception:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def resolve_device(device: str = "auto") -> str:
    """'auto' picks CUDA, then Intel XPU, then CPU."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def sync(device: str) -> None:
    """Wait for queued GPU work (for timing)."""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("xpu"):
        torch.xpu.synchronize()


def load_pipeline(name: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
    from chronos import BaseChronosPipeline

    # load on CPU and move, so every backend (CPU, CUDA, XPU) takes the same path
    pipe = BaseChronosPipeline.from_pretrained(download(name), device_map="cpu", dtype=dtype)
    pipe.model.to(resolve_device(device))
    pipe.model.eval()
    return pipe


def get_stack(pipe) -> StackInfo:
    model = pipe.model
    cls = type(model).__name__
    if cls == "Chronos2Model":
        enc = model.encoder
        n = len(enc.block)
        return StackInfo(enc, "block", n, min_start=0, max_end=n - 1)
    if cls == "Chronos3Model":
        enc = model.encoder
        n = len(enc.block)
        # the last block runs with special arguments (only output positions), keep it out of windows
        return StackInfo(enc, "block", n, min_start=0, max_end=n - 2)
    if cls == "ChronosBoltModelForForecasting":
        enc = model.encoder
        n = len(enc.block)
        # block 0 owns the relative position bias; keep it out of windows
        return StackInfo(enc, "block", n, min_start=1, max_end=n - 1)
    raise NotImplementedError(f"No stack adapter for {cls}")
