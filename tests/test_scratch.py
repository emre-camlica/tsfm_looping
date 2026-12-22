"""Checks for the small Chronos-2 models trained from scratch (scratch.py), on the CPU."""

import numpy as np
import pandas as pd
import pytest
import torch

from tsfm_looping import scratch as SC
from tsfm_looping import synthetic as S
from tsfm_looping.evaluate import forecast
from tsfm_looping.looping import LoopSpec, looped

TINY = dict(d_model=32, n_heads=2, d_ff=64, block_layers=2, k_max=3, device="cpu")


def _cfg(**kw):
    return SC.ScratchConfig(**(dict(run="test", **TINY) | kw))


def _preds(pipe, ctx, plan=None):
    with torch.no_grad(), looped(pipe, plan):
        return pipe.model(context=ctx, num_output_patches=4).quantile_preds


def test_architectures_share_width_and_differ_in_depth():
    n_params = {}
    for arch in SC.ARCHS:
        pipe = SC.build_pipeline(_cfg(arch=arch))
        assert len(pipe.model.encoder.block) == {"shallow": 4, "looped": 4, "deep": 8}[arch]
        assert pipe.model.chronos_config.quantiles == list(S.QUANTILE_LEVELS)
        norms = [m.weight for m in pipe.model.modules() if type(m).__name__ == "Chronos2LayerNorm"]
        assert norms and all(torch.all(w == 1.0) for w in norms)  # T5 initialisation, not Chronos-2's 0.05
        n_params[arch] = SC.count_parameters(pipe)
    assert n_params["shallow"] == n_params["looped"] < n_params["deep"]


def test_initialisation_is_scaled_by_layer_size_and_keeps_activations_small():
    cfg = _cfg(arch="deep", d_model=64, n_heads=4, d_ff=256, k_max=4)
    pipe = SC.build_pipeline(cfg)
    attn = pipe.model.encoder.block[0].layer[0].self_attention
    assert abs(attn.q.weight.std().item() - (64 * 16) ** -0.5) < 0.1 * (64 * 16) ** -0.5
    assert abs(attn.k.weight.std().item() - 64 ** -0.5) < 0.1 * 64 ** -0.5
    ctx, fut = next(SC.batches(cfg, np.random.default_rng(0)))
    pipe.model.eval()
    with torch.no_grad():
        out = pipe.model(context=torch.from_numpy(ctx), num_output_patches=4, future_target=torch.from_numpy(fut))
    assert out.quantile_preds.abs().mean() < 5 and out.loss < 50  # was ~200 and ~1500 with the broken init


def test_one_pass_is_the_plain_stack_and_more_passes_change_the_output():
    cfg = _cfg(arch="looped")
    pipe = SC.build_pipeline(cfg)
    pipe.model.eval()
    ctx = torch.randn(3, S.CONTEXT)
    assert cfg.spec(1) is None
    plain = _preds(pipe, ctx)
    np.testing.assert_allclose(_preds(pipe, ctx, LoopSpec(1, 2, k=1)), plain, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(_preds(pipe, ctx, cfg.spec(3)), plain)


def test_batches_are_fresh_rescaled_and_cover_all_families():
    cfg = _cfg(tasks=("ar_p4", "sines_k2", "nonlinear_c0.5"), batch_size=6, chunk=12)
    stream = SC.batches(cfg, np.random.default_rng(0))
    seen = []
    for _ in range(4):  # crosses a chunk boundary
        ctx, fut = next(stream)
        assert ctx.shape == (6, S.CONTEXT) and fut.shape == (6, S.HORIZON)
        assert ctx.dtype == np.float32 and np.isfinite(ctx).all() and np.isfinite(fut).all()
        np.testing.assert_allclose(ctx.std(axis=1), 1.0, rtol=1e-4)
        seen.append(ctx)
    flat = np.concatenate(seen)
    assert len({row.tobytes() for row in flat}) == len(flat)  # no series repeats


def test_untrained_model_forecasts_the_test_tasks():
    pipe = SC.build_pipeline(_cfg(arch="shallow"))
    pipe.model.eval()
    task = S.make_ar(2, n=4)
    q = forecast(pipe, task.to_eval_task(), batch_size=4)
    assert q.shape == (4, S.HORIZON, len(S.QUANTILE_LEVELS)) and np.isfinite(q).all()


@pytest.mark.parametrize("arch,mode,injection", [
    ("deep", "random", False),
    ("looped", "random", False),
    ("looped", "fixed", True),
    ("looped", "every_pass", False),
])
def test_training_runs_logs_and_reloads(tmp_path, monkeypatch, arch, mode, injection):
    monkeypatch.setattr(SC, "CHECKPOINT_DIR", tmp_path / "ckpt")
    monkeypatch.setattr(SC, "RESULTS_DIR", tmp_path / "results")
    cfg = _cfg(run=f"{arch}_{mode}", arch=arch, train_mode=mode, injection=injection, tasks=("ar_p2", "sines_k1"),
               steps=2, batch_size=4, chunk=8, warmup=1, log_every=1)
    path = SC.train(cfg)
    log = pd.read_csv(tmp_path / "results" / "scratch" / cfg.run / "train_log.csv")
    assert len(log) == 2 and np.isfinite(log["loss"]).all()
    if mode == "every_pass":
        passes = log[["loss_pass1", "loss_pass2", "loss_pass3"]].to_numpy()
        np.testing.assert_allclose(log["loss"], passes @ np.array([1, 2, 3]) / 6, rtol=1e-6)
    elif arch == "looped" and mode == "fixed":
        assert (log["k"] == cfg.k_max).all()
    pipe, inj, loaded = SC.load_scratch(cfg.run, "cpu")
    assert loaded == cfg and (inj is not None) == injection
    initial = SC.build_pipeline(cfg).model.state_dict()
    trained = torch.load(path, weights_only=True)["model"]
    assert any(not torch.equal(trained[k], initial[k]) for k in initial)
    assert all(torch.equal(pipe.model.state_dict()[k], trained[k]) for k in trained)
