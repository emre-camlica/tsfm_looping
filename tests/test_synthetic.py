"""Checks that the synthetic tasks and their ideal forecasts are what they claim to be."""

import numpy as np

from tsfm_looping import synthetic as S
from tsfm_looping.evaluate import score


def coverage(task, q):
    """Share of future values inside the 10%-90% forecast interval (should be about 0.8)."""
    lo, hi = q[..., 0], q[..., -1]
    return float(((task.future >= lo) & (task.future <= hi)).mean())


def test_psi_weights_ar1():
    psi = S.psi_weights(np.array([[0.5]]), 6)
    assert np.allclose(psi[0], 0.5 ** np.arange(6))


def test_coefficients_stable_at_high_order():
    coef = S.stable_ar_coefficients(np.random.default_rng(0), 50, 32)
    roots = [np.abs(np.roots(np.r_[1.0, -a])).max() for a in coef]
    assert max(roots) < 1.0 and np.abs(coef).max() < 10


def test_ideal_forecasts_are_calibrated():
    for task in [S.make_ar(8, 100), S.make_sines(4, 100), S.make_nonlinear(2.0, 40)]:
        assert abs(coverage(task, task.ideal) - 0.8) < 0.03, task.name


def test_ideal_beats_linear_fit():
    for task in [S.make_sines(4, 100), S.make_nonlinear(4.0, 40)]:
        ideal, linear = S.series_losses(task, task.ideal), S.series_losses(task, task.linear)
        assert S.wql(ideal) < S.wql(linear), task.name


def test_nonlinear_without_nonlinearity_matches_linear_formula():
    rng = np.random.default_rng(0)
    proc = S.NonlinearAR.sample(rng, 20, c=0.0, sigma=0.5)
    past = proc.simulate(rng, S.CONTEXT)
    simulated = proc.quantiles(rng, past, 16, paths=4000)
    exact = S.ar_quantiles(proc.a, past, 16, 0.5)
    # error relative to each forecast's spread; with 4000 paths the sampling error of the 0.1 / 0.9
    # quantiles is about 0.027 standard deviations
    spread = (exact[..., -1] - exact[..., 0])[..., None] / (2 * 1.2816)
    err = np.abs(simulated - exact) / spread
    assert err.mean() < 0.03 and err.max() < 0.15


def test_wql_and_mase_match_fev():
    task = S.make_ar(4, 50)
    q = task.linear.astype(np.float32)
    ours = S.series_losses(task, q.astype(np.float64))
    theirs = score(task.to_eval_task(), q)
    assert np.isclose(S.wql(ours), theirs["WQL"], rtol=1e-4)
    assert np.isclose(S.mase(ours), theirs["MASE"], rtol=1e-4)
