"""Looping experiments on time-series foundation models."""

import os

# torch 2.16 routes a few ops (e.g. the outer product in rotary embeddings) through Triton kernels,
# which need a C compiler on Windows. Turning them off makes torch use its built-in kernels, so the
# Intel XPU backend works without a compiler. It must be set before torch is imported.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
