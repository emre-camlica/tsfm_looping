"""Synthetic forecasting tasks whose generating process is known.

Every series is simulated from a process we choose, so the best possible forecast (the *ideal*
forecast) can be computed: exactly for the two linear families, and by simulating the true process
many times for the nonlinear one. A model is judged by how far it falls short of the ideal
forecast, which removes the error that no forecaster could avoid.

Three families, each with a setting that makes it harder:

* ``ar``: linear autoregression, x_t = a_1 x_{t-1} + ... + a_p x_{t-p} + noise, with random stable
  coefficients: p/2 noisy oscillations at different frequencies (periods 2 to 256). Harder with
  larger order p: more coefficients to infer from the input.
* ``sines``: a sum of k sine waves with random periods (8 to 256 steps), plus noise. Harder with
  more waves, which have to be separated before they can be continued.
* ``nonlinear``: x_t = (linear autoregression of order d) + c * (random small tanh network of the
  last d values) + noise. Harder with larger c: forecasting many steps ahead means applying an
  unknown nonlinear function again and again. (In practice the linear fit falls short mostly in
  the first forecast steps, so the difficulty lies more in learning the function than in iterating
  it.)

Every task also carries a *linear fit* forecast: an autoregression fitted by least squares to the
input of each series. It shows how much of the ideal forecast can be recovered from the input with
a simple method.

Series are rescaled by the standard deviation of their input, so that every series carries the same
weight in the metrics; forecasting difficulty does not depend on scale.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from .data import EvalTask

QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CONTEXT = 1024
HORIZON = 64
BURN_IN = 1000
N_BLOCKS = 4  # horizon blocks for error by forecast step (steps 1-16, 17-32, ...)

AR_ORDERS = [2, 4, 8, 16, 32]
SINE_COUNTS = [1, 2, 4, 8]
NONLINEAR_STRENGTHS = [0.0, 1.0, 2.0, 4.0, 8.0]
NONLINEAR_NOISE = 0.5
NONLINEAR_LAGS = 8
NONLINEAR_HIDDEN = 32


@dataclass
class SynthTask:
    name: str
    family: str
    difficulty: float  # p, k or c
    past: np.ndarray  # [N, CONTEXT]
    future: np.ndarray  # [N, HORIZON]
    ideal: np.ndarray  # [N, HORIZON, Q] quantiles of the best possible forecast
    linear: np.ndarray  # [N, HORIZON, Q] quantiles of the least-squares linear fit
    quantile_levels: tuple = tuple(QUANTILE_LEVELS)

    @property
    def n_series(self) -> int:
        return len(self.past)

    def to_eval_task(self) -> EvalTask:
        return EvalTask(name=self.name, horizon=self.future.shape[1], seasonality=1,
                        quantile_levels=list(self.quantile_levels), past=list(self.past.astype(np.float32)),
                        future=self.future.astype(np.float32), n_series_total=self.n_series)


# ----------------------------------------------------------------------------- linear processes


def _z(levels) -> np.ndarray:
    return np.array([NormalDist().inv_cdf(q) for q in levels])


def stable_ar_coefficients(rng: np.random.Generator, n: int, p: int, modulus=(0.85, 0.99),
                           max_period: float = 256.0) -> np.ndarray:
    """[n, p] coefficients a with x_t = sum_i a_i x_{t-i}; roots are p/2 random conjugate pairs.

    Each pair gets its own band of frequencies between period 2 and ``max_period`` (stratified
    angles). Roots crowded into a narrow band give huge coefficients and, in floating point, an
    unstable process; spreading them keeps every coefficient of order 1.
    """
    assert p % 2 == 0, "order must be even (conjugate root pairs)"
    m = p // 2
    lo, hi = 2 * np.pi / max_period, np.pi
    angle = lo + (np.arange(m) + rng.uniform(0.1, 0.9, size=(n, m))) * (hi - lo) / m
    roots = rng.uniform(*modulus, size=(n, m)) * np.exp(1j * angle)
    roots = np.concatenate([roots, roots.conj()], axis=1)
    coef = np.stack([-np.poly(r)[1:].real for r in roots])
    worst = max(np.abs(np.roots(np.r_[1.0, -a])).max() for a in coef)
    assert worst < 1.0, f"unstable AR coefficients (largest root modulus {worst:.4f})"
    return coef


def psi_weights(coef: np.ndarray, h: int) -> np.ndarray:
    """[n, h] moving-average weights psi_0..psi_{h-1} of an AR process (psi_0 = 1)."""
    n, p = coef.shape
    psi = np.zeros((n, h))
    psi[:, 0] = 1.0
    for j in range(1, h):
        m = min(j, p)
        psi[:, j] = (coef[:, :m] * psi[:, j - m:j][:, ::-1]).sum(1)
    return psi


def ar_mean_forecast(coef: np.ndarray, past: np.ndarray, h: int, intercept=None) -> np.ndarray:
    """[n, h] conditional mean of an AR process given the past (last values are the newest)."""
    p = coef.shape[1]
    buf = past[:, -p:].astype(float).copy()
    out = np.empty((len(past), h))
    c0 = 0.0 if intercept is None else intercept
    for t in range(h):
        nxt = c0 + (coef * buf[:, ::-1]).sum(1)
        out[:, t] = nxt
        buf = np.concatenate([buf[:, 1:], nxt[:, None]], axis=1)
    return out


def ar_quantiles(coef, past, h, sigma, levels=QUANTILE_LEVELS, intercept=None) -> np.ndarray:
    """[n, h, Q] Gaussian forecast quantiles of an AR process with noise std sigma ([n] or scalar)."""
    mean = ar_mean_forecast(coef, past, h, intercept)
    sd = np.sqrt(np.cumsum(psi_weights(coef, h) ** 2, axis=1)) * np.reshape(sigma, (-1, 1))
    return mean[..., None] + sd[..., None] * _z(levels)


def simulate_ar(rng, coef, length, sigma=1.0) -> np.ndarray:
    n, p = coef.shape
    x = np.zeros((n, length + BURN_IN))
    e = rng.normal(0.0, sigma, size=x.shape)
    for t in range(p, x.shape[1]):
        x[:, t] = (coef * x[:, t - p:t][:, ::-1]).sum(1) + e[:, t]
    return x[:, BURN_IN:]


def linear_fit_quantiles(past: np.ndarray, q: int, h: int, levels=QUANTILE_LEVELS) -> np.ndarray:
    """Least-squares AR(q) with intercept, fitted to each series' input; Gaussian quantiles."""
    n, c = past.shape
    coef = np.empty((n, q))
    icpt = np.empty(n)
    sigma = np.empty(n)
    for i, x in enumerate(past):
        lags = np.lib.stride_tricks.sliding_window_view(x[:-1], q)[:, ::-1]  # row t: x_{t-1}..x_{t-q}
        design = np.column_stack([np.ones(len(lags)), lags])
        target = x[q:]
        beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ beta
        icpt[i], coef[i] = beta[0], beta[1:]
        sigma[i] = np.sqrt(resid @ resid / max(1, len(target) - q - 1))
    return ar_quantiles(coef, past, h, sigma, levels, intercept=icpt)


# ----------------------------------------------------------------------------- families


def _rng(name: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(name.encode()), seed])


def _rescale(past, future, *quantiles):
    s = past.std(axis=1, keepdims=True)
    return (past / s, future / s, *[q / s[..., None] for q in quantiles])


def make_ar(p: int, n: int, seed: int = 0) -> SynthTask:
    name = f"ar_p{p}"
    rng = _rng(name, seed)
    coef = stable_ar_coefficients(rng, n, p)
    x = simulate_ar(rng, coef, CONTEXT + HORIZON)
    past, future = x[:, :CONTEXT], x[:, CONTEXT:]
    ideal = ar_quantiles(coef, past, HORIZON, 1.0)
    linear = linear_fit_quantiles(past, p, HORIZON)
    past, future, ideal, linear = _rescale(past, future, ideal, linear)
    return SynthTask(name, "ar", p, past, future, ideal, linear)


def simulate_sines(rng, n: int, k: int, length: int, noise: float = 0.25):
    """Sum of k sine waves (periods 8-256, amplitudes 0.5-1.5) plus Gaussian noise.

    Returns (observed series, noise-free signal, noise std per series)."""
    per = np.exp(rng.uniform(np.log(8.0), np.log(256.0), size=(n, k)))
    amp = rng.uniform(0.5, 1.5, size=(n, k))
    phase = rng.uniform(0, 2 * np.pi, size=(n, k))
    t = np.arange(length)
    signal = (amp[..., None] * np.sin(2 * np.pi * t / per[..., None] + phase[..., None])).sum(1)
    sigma = noise * np.sqrt((amp ** 2).sum(1) / 2)  # noise relative to the signal's standard deviation
    x = signal + sigma[:, None] * rng.normal(size=signal.shape)
    return x, signal, sigma


def make_sines(k: int, n: int, seed: int = 0, noise: float = 0.25) -> SynthTask:
    name = f"sines_k{k}"
    rng = _rng(name, seed)
    x, signal, sigma = simulate_sines(rng, n, k, CONTEXT + HORIZON, noise)
    past, future = x[:, :CONTEXT], x[:, CONTEXT:]
    ideal = signal[:, CONTEXT:, None] + sigma[:, None, None] * _z(QUANTILE_LEVELS)
    linear = linear_fit_quantiles(past, 64, HORIZON)
    past, future, ideal, linear = _rescale(past, future, ideal, linear)
    return SynthTask(name, "sines", k, past, future, ideal, linear)


@dataclass
class NonlinearAR:
    """x_t = a . u_t + c * w2 . tanh(W1 u_t + b) + e_t with u_t = (x_{t-1}, ..., x_{t-d}), e_t ~ N(0, sigma^2)."""

    a: np.ndarray  # [n, d]
    w1: np.ndarray  # [n, hidden, d]
    b: np.ndarray  # [n, hidden]
    w2: np.ndarray  # [n, hidden]
    c: float
    sigma: float = 1.0

    @classmethod
    def sample(cls, rng, n, c, d=NONLINEAR_LAGS, hidden=NONLINEAR_HIDDEN, gain=1.5, sigma=1.0):
        a = stable_ar_coefficients(rng, n, d, modulus=(0.5, 0.9), max_period=64.0)
        s0 = sigma * np.sqrt((psi_weights(a, 500) ** 2).sum(1))  # std of the linear part alone
        w1 = rng.normal(0, gain / np.sqrt(d), size=(n, hidden, d)) / s0[:, None, None]
        b = rng.normal(0, 0.5, size=(n, hidden))
        w2 = rng.normal(0, 1 / np.sqrt(hidden), size=(n, hidden))
        return cls(a, w1, b, w2, c, sigma)

    def step(self, u: np.ndarray, idx=slice(None)) -> np.ndarray:
        """Noise-free next value for states u [n, m, d] (newest lag first)."""
        lin = np.einsum("nd,nmd->nm", self.a[idx], u)
        if self.c == 0:
            return lin
        hid = np.tanh(np.einsum("nhd,nmd->nmh", self.w1[idx], u) + self.b[idx][:, None, :])
        return lin + self.c * np.einsum("nh,nmh->nm", self.w2[idx], hid)

    def simulate(self, rng, length) -> np.ndarray:
        n, d = self.a.shape
        x = np.zeros((n, length + BURN_IN))
        e = rng.normal(0.0, self.sigma, size=x.shape)
        for t in range(d, x.shape[1]):
            u = x[:, t - d:t][:, ::-1][:, None, :]
            x[:, t] = self.step(u)[:, 0] + e[:, t]
        return x[:, BURN_IN:]

    def quantiles(self, rng, past, h, levels=QUANTILE_LEVELS, paths=2000, chunk=50) -> np.ndarray:
        """[n, h, Q] forecast quantiles from `paths` simulated continuations of the true process."""
        n, d = self.a.shape
        out = np.empty((n, h, len(levels)))
        for lo in range(0, n, chunk):
            idx = slice(lo, min(n, lo + chunk))
            u = np.repeat(past[idx, -d:][:, ::-1][:, None, :], paths, axis=1)  # [n, m, d] newest first
            sims = np.empty((u.shape[0], paths, h))
            for t in range(h):
                nxt = self.step(u, idx) + rng.normal(0.0, self.sigma, size=u.shape[:2])
                sims[:, :, t] = nxt
                u = np.concatenate([nxt[..., None], u[..., :-1]], axis=2)
            out[idx] = np.quantile(sims, levels, axis=1).transpose(1, 2, 0)
        return out


def make_nonlinear(c: float, n: int, seed: int = 0) -> SynthTask:
    name = f"nonlinear_c{c:g}"
    rng = _rng(name, seed)
    proc = NonlinearAR.sample(rng, n, c, sigma=NONLINEAR_NOISE)
    x = proc.simulate(rng, CONTEXT + HORIZON)
    past, future = x[:, :CONTEXT], x[:, CONTEXT:]
    ideal = proc.quantiles(rng, past, HORIZON)
    linear = linear_fit_quantiles(past, 32, HORIZON)
    past, future, ideal, linear = _rescale(past, future, ideal, linear)
    return SynthTask(name, "nonlinear", c, past, future, ideal, linear)


# ----------------------------------------------------------------------------- training data

TRAIN_SINE_COUNTS = [1, 2, 3, 4]
TRAIN_NONLINEAR_STRENGTHS = [0.0, 0.5, 1.0, 1.5, 2.0]


def make_training_series(n_per_family: int = 10_000, seed: int = 0, length: int = 2048) -> list[np.ndarray]:
    """Series for fine-tuning on the easier levels only: 1-4 sine waves and nonlinear strength 0-2.

    The harder test levels (8 waves, strength 4 and 8) are never seen in training. The random stream
    is separate from the test suite's, so no test series appears in training. Each series is
    rescaled to unit standard deviation; the model's own scaling makes this immaterial.
    """
    rng = np.random.default_rng([zlib.crc32(b"train"), seed])
    out = []
    for k in TRAIN_SINE_COUNTS:
        x, _, _ = simulate_sines(rng, n_per_family // len(TRAIN_SINE_COUNTS), k, length)
        out.extend(x)
    for c in TRAIN_NONLINEAR_STRENGTHS:
        proc = NonlinearAR.sample(rng, n_per_family // len(TRAIN_NONLINEAR_STRENGTHS), c, sigma=NONLINEAR_NOISE)
        out.extend(proc.simulate(rng, length))
    order = rng.permutation(len(out))
    return [(out[i] / out[i].std()).astype(np.float32) for i in order]


def make_suite(n: int = 500, seed: int = 0) -> list[SynthTask]:
    return ([make_ar(p, n, seed) for p in AR_ORDERS]
            + [make_sines(k, n, seed) for k in SINE_COUNTS]
            + [make_nonlinear(c, n, seed) for c in NONLINEAR_STRENGTHS])


# ----------------------------------------------------------------------------- per-series losses


def series_losses(task: SynthTask, q: np.ndarray) -> dict[str, np.ndarray]:
    """Per-series losses by horizon block, so that any aggregate and bootstrap can be formed later.

    ``pinball``: [N, B] sum over steps in the block and over quantiles of the quantile loss.
    ``abs_err``: [N, B] sum over steps in the block of |y - median|.
    ``abs_y``: [N] sum of |y| over the horizon (WQL denominator).
    ``naive_scale``: [N] mean |x_t - x_{t-1}| over the input (MASE denominator, seasonality 1).
    WQL of a set of series = 2 * pinball.sum() / (Q * abs_y.sum()), as in fev.
    """
    y = task.future
    levels = np.array(task.quantile_levels)
    diff = y[..., None] - q
    pin = np.maximum(levels * diff, (levels - 1) * diff).sum(-1)  # [N, H]
    med = q[..., list(task.quantile_levels).index(0.5)]
    blocks = np.array_split(np.arange(y.shape[1]), N_BLOCKS)
    return {
        "pinball": np.stack([pin[:, b].sum(1) for b in blocks], axis=1),
        "abs_err": np.stack([np.abs(y - med)[:, b].sum(1) for b in blocks], axis=1),
        "abs_y": np.abs(y).sum(1),
        "naive_scale": np.abs(np.diff(task.past, axis=1)).mean(1),
    }


def wql(losses: dict, idx=slice(None), blocks=slice(None)) -> float:
    q = len(QUANTILE_LEVELS)
    return float(2 * losses["pinball"][idx][:, blocks].sum() / (q * losses["abs_y"][idx].sum()))


def mase(losses: dict, idx=slice(None)) -> float:
    per_series = losses["abs_err"][idx].sum(1) / HORIZON / losses["naive_scale"][idx]
    return float(per_series.mean())
