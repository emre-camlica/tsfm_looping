"""Checks for input injection and looped fine-tuning (Chronos-2-small, synthetic data, CPU)."""

import numpy as np
import pytest
import torch

from tsfm_looping.looping import Injection, LoopSpec, looped
from tsfm_looping.models import load_pipeline


def _context(n=8, length=256, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(length + 32)
    y = np.stack([10 + 3 * np.sin(2 * np.pi * t / (12 + i)) + rng.normal(0, 0.5, t.size) for i in range(n)])
    y = torch.tensor(y, dtype=torch.float32)
    return y[:, :length], y[:, length:]


@pytest.fixture(scope="module")
def pipe():
    return load_pipeline("chronos-2-small")


def _forward(pipe, ctx, plan=None, injection=None):
    with torch.no_grad(), looped(pipe, plan, injection=injection):
        return pipe.model(context=ctx, num_output_patches=2).quantile_preds


def test_untrained_injection_is_naive_loop(pipe):
    ctx, _ = _context()
    spec = LoopSpec(2, 3, k=3, strategy="naive")
    inj = Injection(pipe.model.config.d_model)
    np.testing.assert_allclose(_forward(pipe, ctx, spec, inj), _forward(pipe, ctx, spec), rtol=1e-5, atol=1e-5)


def test_injection_leaves_k1_unchanged_and_acts_for_k2(pipe):
    ctx, _ = _context()
    inj = Injection(pipe.model.config.d_model)
    with torch.no_grad():
        inj.delta.fill_(0.5)
    base = _forward(pipe, ctx)
    k1 = _forward(pipe, ctx, LoopSpec(2, 3, k=1, strategy="naive"), inj)
    np.testing.assert_allclose(k1, base, rtol=1e-5, atol=1e-5)
    spec2 = LoopSpec(2, 3, k=2, strategy="naive")
    assert not np.allclose(_forward(pipe, ctx, spec2, inj), _forward(pipe, ctx, spec2))


def test_injection_rejects_other_strategies(pipe):
    inj = Injection(pipe.model.config.d_model)
    with pytest.raises(AssertionError):
        with looped(pipe, LoopSpec(2, 3, k=2, strategy="euler"), injection=inj):
            pass


def test_looped_training_step_reaches_window_and_injection(pipe):
    ctx, fut = _context()
    model = pipe.model
    inj = Injection(model.config.d_model)
    with torch.no_grad():
        inj.delta.fill_(0.1)  # with delta = 0, w_in gets no gradient
    model.train()
    try:
        with looped(pipe, LoopSpec(2, 3, k=3, strategy="naive"), injection=inj):
            loss = model(context=ctx, future_target=fut, num_output_patches=2).loss
        loss.backward()
        window_grads = [p.grad for p in model.encoder.block[2].parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in window_grads)
        assert inj.delta.grad is not None and inj.delta.grad.abs().sum() > 0
        assert inj.w_in.weight.grad is not None and inj.w_in.weight.grad.abs().sum() > 0
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()


def test_training_corpus_batches(pipe):
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    series = [np.sin(np.arange(n) / 7).astype(np.float32) for n in (128, 300, 1024, 2048)]
    ds = Chronos2Dataset(inputs=series, context_length=512, prediction_length=64, batch_size=4,
                         output_patch_size=pipe.model.chronos_config.output_patch_size, min_past=64,
                         mode=DatasetMode.TRAIN)
    batch = next(iter(ds))
    assert batch["context"].shape[0] == 4 and batch["context"].shape[1] <= 512
    assert batch["future_target"].shape == (4, 64)


def test_deep_supervision_on_synthetic_data(tmp_path, monkeypatch):
    """Two steps with a loss after every pass: every pass is logged, and the weights change."""
    import pandas as pd

    from tsfm_looping import train as T

    monkeypatch.setattr(T, "CHECKPOINT_DIR", tmp_path / "ckpt")
    monkeypatch.setattr(T, "RESULTS_DIR", tmp_path / "results")
    cfg = T.TrainConfig(run="deep_test", loop_start=2, loop_end=3, k_max=3, deep_supervision=True,
                        data="synthetic", n_synthetic=40, steps=2, batch_size=4, context_length=128,
                        prediction_length=16, warmup=1, lr=1e-3, device="cpu", log_every=1)
    path = T.train(cfg)
    log = pd.read_csv(tmp_path / "results" / "chronos-2-small" / "finetune" / "deep_test" / "train_log.csv")
    assert {"loss_pass1", "loss_pass2", "loss_pass3"} <= set(log.columns)
    assert np.isfinite(log[["loss", "loss_pass1", "loss_pass2", "loss_pass3"]].to_numpy()).all()
    expected = (1 * log.loss_pass1 + 2 * log.loss_pass2 + 3 * log.loss_pass3) / 6
    np.testing.assert_allclose(log.loss, expected, rtol=1e-6)
    trained = torch.load(path, weights_only=True)["model"]
    original = load_pipeline("chronos-2-small").model.state_dict()
    assert any(not torch.equal(trained[k], original[k]) for k in original)
