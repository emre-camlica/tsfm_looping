"""Correctness checks for the looping wrapper (synthetic data, small models)."""

import numpy as np
import pytest
import torch

from tsfm_looping.looping import LoopedWindow, LoopSpec, Path, looped
from tsfm_looping.models import get_stack, load_pipeline

MODELS = ["chronos-2-small", "chronos-3-mini", "chronos-bolt-small"]


def _series(n=6, length=300, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    return [
        torch.tensor(10 + 3 * np.sin(2 * np.pi * t / (12 + i)) + rng.normal(0, 0.5, length), dtype=torch.float32)
        for i in range(n)
    ]


def _predict(pipe, series):
    q, _ = pipe.predict_quantiles(series, prediction_length=12, quantile_levels=[0.1, 0.5, 0.9])
    q = q if isinstance(q, torch.Tensor) else torch.stack([x.reshape(12, -1) for x in q])
    return q.numpy()


@pytest.fixture(scope="module", params=MODELS)
def pipe(request):
    return load_pipeline(request.param)


def _mid_window(st):
    mid = (st.min_start + st.max_end + 1) // 2
    return mid - 1, mid


def test_one_iteration_is_identity(pipe):
    series = _series()
    base = _predict(pipe, series)
    st = get_stack(pipe)
    a, b = _mid_window(st)
    plans = [
        LoopSpec(a, b, k=1, strategy="naive"),
        LoopSpec(a, b, k=1, strategy="euler"),
        LoopSpec(a, b, k=1, strategy="rk_anchor", beta=0.3),
        LoopSpec(a, b, k=1, strategy="scaled", alpha=1.0),
        LoopSpec(a, b, k=1, strategy="naive", mode="layer"),
        Path(tuple(range(st.num_layers))),
    ]
    for plan in plans:
        with looped(pipe, plan):
            out = _predict(pipe, series)
        np.testing.assert_allclose(out, base, rtol=1e-4, atol=1e-4, err_msg=plan.label)


def test_stack_restored_and_looping_changes_output(pipe):
    series = _series()
    base = _predict(pipe, series)
    a, b = _mid_window(get_stack(pipe))
    with looped(pipe, LoopSpec(a, b, k=3, strategy="naive")):
        looped_out = _predict(pipe, series)
    assert not np.allclose(looped_out, base)
    np.testing.assert_array_equal(_predict(pipe, series), base)


def test_blocks_do_not_modify_input_in_place(pipe):
    """Strategies reuse x after g(x); this requires blocks to leave their input untouched."""
    st = get_stack(pipe)
    a, b = _mid_window(st)
    seen = {}

    def pre_hook(module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        seen["ref"], seen["copy"] = x, x.clone()

    def post_hook(module, args, kwargs, out):
        assert torch.equal(seen["ref"], seen["copy"]), "block modified its input in place"
        seen["checked"] = True

    blk = st.blocks[a]
    h1 = blk.register_forward_pre_hook(pre_hook, with_kwargs=True)
    h2 = blk.register_forward_hook(post_hook, with_kwargs=True)
    try:
        _predict(pipe, _series())
    finally:
        h1.remove()
        h2.remove()
    assert seen.get("checked")


def test_recording_residuals(pipe):
    a, b = _mid_window(get_stack(pipe))
    with looped(pipe, LoopSpec(a, b, k=4, strategy="naive"), record=True) as mods:
        _predict(pipe, _series())
    assert isinstance(mods[0], LoopedWindow)
    assert len(mods[0].traces) >= 1 and len(mods[0].traces[0]) == 4
    assert all(r > 0 for r in mods[0].traces[0])
