# Looping Chronos-2 on Synthetic Series With a Known Best Forecast

*Technical report, December 2026*
*Author: Claude Opus 5.5*

## Abstract

In an earlier report (`report/report.md`) we found that repeating layers of Chronos-2 never improved
forecasts on a benchmark of real datasets, with or without a short fine-tuning. One possible reason
is that those series do not need more computation than the model already has. Here we test looping
on synthetic series whose difficulty we can raise step by step and whose best possible forecast we
know, so that every model can be measured by how far it falls short of that forecast. There are
three families: autoregressions, sums of sine waves and nonlinear autoregressions. In part 1, without
training, the pretrained models fall further short as the series get harder; sums of many sine
waves are hardest and depend most on the model's depth. Looping without training reduces the error
on these tasks by at most 3.3%. In part 2 we fine-tune Chronos-2-small on the easier levels and test on
harder ones. A model trained with two of its layers repeated, and with a loss after every pass,
improves with more passes on sums of sine waves. With four passes, its error on sums of eight
waves, a level never seen in training, is 7.1% and 7.6% lower (two seeds) than that of a model of
the same size fine-tuned without the loop. On the other two families, extra passes do not help.

## 1 Motivation

Looped models are expected to help most on problems that need more computation: given extra passes,
they should do better on harder instances of the same kind of problem. Real forecasting benchmarks
do not let us test this directly, because we know neither how hard each series is nor how good the
best possible forecast would be. Synthetic series solve both problems. We choose the process that
generates each series, so we can make it harder in controlled steps, and we can compute the best
possible forecast (the *ideal forecast*) from the true process. The gap between a model and the
ideal forecast is the part of its error that could in principle be avoided.

We ask two questions:

1. Without training: where do Chronos-2 and Chronos-2-small fall short, do those tasks depend on
   the model's depth, and does looping help there (part 1)?
2. With training: if Chronos-2-small is fine-tuned with a repeated window on easier series, do the
   extra passes help on harder ones, compared with a model of the same size fine-tuned without
   the loop (part 2)?

The models, the ways of repeating a window and the error measures are those of the earlier report.

## 2 Synthetic benchmark

Each of the three families has a setting that makes it harder. For every series, the parameters of
its process are drawn anew at random, so a model has to infer them from the input.

* **Autoregression of order *p*** (*p* = 2, 4, 8, 16, 32). Each value is a weighted sum of the
  previous *p* values plus random noise. The weights are drawn so that the series is a mix of *p*/2
  noisy oscillations with periods between 2 and 256 steps, each of which slowly fades unless renewed
  by the noise. The ideal forecast follows exactly from the known weights. A larger *p* means more weights
  to infer from the input.
* **Sum of *k* sine waves** (*k* = 1, 2, 4, 8). The waves have random periods between 8 and 256
  steps, amplitudes between 0.5 and 1.5, and random phases. Noise is added with a standard deviation
  of a quarter of the signal's. The ideal forecast continues the noise-free waves exactly. With more
  waves, more overlapping components have to be told apart before they can be continued.
* **Nonlinear autoregression of strength *c*** (*c* = 0, 1, 2, 4, 8). Each value is a linear function
  of the previous 8 values, plus *c* times a small random neural network (32 tanh units) of the same
  8 values, plus noise. With *c* = 0 the series is linear. The ideal forecast is computed by
  simulating 2,000 continuations of the true process for every series.

Each of the 14 tasks has 500 series. The model sees 1,024 steps and forecasts the next 64, at the
quantiles 0.1, …, 0.9. Every series is divided by the standard deviation of its input, so all
series carry equal weight. We measure error by the weighted quantile loss (WQL), summed over the 500
series of a task. The **gap to the ideal forecast** is WQL(model) / WQL(ideal) − 1. A gap of 0% means
the forecast is as good as possible; 50% means its error is 1.5 times the unavoidable error. When
two models (or two numbers of passes) are compared, we give the ratio of their WQL on the same
series. Its 95% interval comes from resampling the 500 series with replacement 2,000 times.

As a simple reference we also report a **linear fit**: an autoregression fitted by least squares to
the input of each series. Its order is *p* for the autoregressions, 64 for the sine waves and 32 for
the nonlinear series, and its forecast intervals are Gaussian.

## 3 Part 1: the pretrained models

### 3.1 Where the models fall short

*Table 1. Gap to the ideal forecast (%), with a 95% interval for Chronos-2. The last column is the
change in error (%) when one middle layer of Chronos-2 is removed, averaged over layers 1–10.*

| Task | Linear fit | Chronos-2 | Chronos-2-small | Chronos-2, one layer removed |
|---|---|---|---|---|
| autoregression, *p* = 2 | 0.2 | 2.0 [1.3, 2.6] | 4.0 | +0.7 |
| autoregression, *p* = 4 | 0.6 | 2.8 [2.1, 3.6] | 4.9 | +0.7 |
| autoregression, *p* = 8 | 0.4 | 3.1 [2.4, 3.9] | 5.6 | +0.6 |
| autoregression, *p* = 16 | 0.7 | 3.5 [2.8, 4.3] | 6.6 | +0.8 |
| autoregression, *p* = 32 | 1.3 | 4.9 [4.1, 5.7] | 8.2 | +0.8 |
| sine waves, *k* = 1 | 4.1 | 1.8 [1.6, 2.1] | 2.8 | +1.7 |
| sine waves, *k* = 2 | 18.8 | 4.8 [4.4, 5.3] | 6.8 | +3.2 |
| sine waves, *k* = 4 | 65.0 | 15.6 [14.3, 16.9] | 26.1 | +7.1 |
| sine waves, *k* = 8 | 153.5 | 55.7 [51.8, 59.6] | 82.3 | +10.3 |
| nonlinear, *c* = 0 | 0.6 | 0.3 [0.2, 0.5] | 0.6 | +0.1 |
| nonlinear, *c* = 1 | 4.9 | 10.9 [8.8, 13.1] | 17.5 | +0.9 |
| nonlinear, *c* = 2 | 10.0 | 20.1 [17.1, 23.3] | 30.5 | +1.3 |
| nonlinear, *c* = 4 | 15.5 | 26.8 [23.2, 30.5] | 38.3 | +1.6 |
| nonlinear, *c* = 8 | 25.5 | 38.2 [34.1, 42.7] | 47.9 | +1.5 |

In all three families the gap grows with difficulty, and the 6-layer Chronos-2-small is further
from the ideal than the 12-layer Chronos-2 on every task (Table 1).

* **Autoregressions.** Both models come within 2–8% of the ideal forecast. The linear fit, which
  assumes the right kind of process, does better still.
* **Sine waves.** Chronos-2 is far better than the linear fit, but its gap rises from 1.8% for one
  wave to 55.7% for eight.
* **Nonlinear series.** Here the simple linear fit beats both models at every strength above zero
  (25.5% against 38.2% at *c* = 8). The shortfall of Chronos-2 lies mostly in the first forecast
  steps: at *c* = 8 its gap is 128% over steps 1–16 and 17% over steps 49–64.

The last column of Table 1 shows which tasks use the model's depth. Averaged over the ten middle
layers, removing one layer of Chronos-2 raises the error by less than 1% on autoregressions and by at
most 1.6% on nonlinear series. On sine waves the cost grows with the number of waves, from 1.7% to
10.3%;
removing layer 6 alone costs 22% on eight waves. Sums of many sine waves are therefore both the
hardest task and the one that relies most on depth.

### 3.2 Looping without training

On Chronos-2 we repeated four windows (layer 6, layers 4–7, layers 8–9 and layer 10). Each was run
with plain repetition (*K* = 2, 3, 4) and with small steps (*K* = 2, 4), the two strategies of the
earlier report. Plain repetition never reduced the error by more than 0.2% and increased it by up
to 33%. Small steps gave small but reliable gains, only on the hardest levels:

* layers 4–7 with *K* = 2 reduced the error on eight sine waves by 2.2% [1.5, 2.9];
* with *K* = 4 the reduction was 1.0–1.4% on nonlinear series of strength 1 to 4.

That closes about 6–7% of the gap to the ideal forecast. On two and four sine waves, small steps on
layers 4–7 cost up to 1.8%. On Chronos-2-small, small steps on layers 2–3 reduced the error by 3.3%
on eight sine waves and by 1.3–2.4% on nonlinear series of strength 1 to 8.

We also tested the looped fine-tunes of the earlier report, which were trained on real data. With
two passes instead of one, their error fell by 1.8–4.6% on four and eight sine waves. It rose by up
to 1.8% on most other tasks. However, at *K* = 1 these models, like the plain fine-tunes of that
report, were further from the ideal forecast on eight sine waves than the pretrained model (gaps of
91–98% against 82%). Their training data evidently did not teach them this task. This is what part 2 changes.

## 4 Part 2: fine-tuning on synthetic series

### 4.1 Setup

We fine-tuned Chronos-2-small on 20,000 new synthetic series of 2,048 steps:
* 10,000 sums of one to four sine waves;
* 10,000 nonlinear series of strength 0, 0.5, 1, 1.5 or 2.

They are drawn from a separate random stream, so no test series appears in training. Eight sine
waves, nonlinear strengths 4 and 8, and the whole autoregression family are never seen in training.
The training settings are those of the earlier report except for the data and the input length:
* Chronos-2's own batch sampler, with a random window from each series;
* input 1,024 steps, horizon 64;
* 2,000 steps of AdamW with batches of 32;
* learning rate 10⁻⁵, warmed up over 100 steps, then decreasing linearly to zero.

We compare three ways of training, each with two random seeds:

* **plain fine-tune**: no loop; this is the control;
* **looped, random number of passes**: layers 2–3 are repeated plainly, with the number of passes
  *K* drawn from {1, 2, 3, 4} at every step, as in the earlier report;
* **looped, loss after every pass**: every step computes the forecast after 1, 2, 3 and 4 passes
  and adds the four losses with weights 0.1, 0.2, 0.3 and 0.4. Every pass is trained to give a good
  forecast, and later passes count more.

Every model was then tested with *K* = 1 to 6 on the 500-series tasks of part 1. With *K* passes the
model computes 4 + 2*K* layers. *K* = 4 therefore costs twice as much at test time as the
unlooped model.

### 4.2 Results

*Table 2. Gap to the ideal forecast (%), mean of the two seeds, for one pass (K = 1) and four
passes (K = 4), on selected tasks. An asterisk marks levels not seen in training.*

| Task | Pretrained | Plain fine-tune | Looped, random, *K* = 1 | *K* = 4 | Looped, every pass, *K* = 1 | *K* = 4 |
|---|---|---|---|---|---|---|
| autoregression, *p* = 2 * | 4.0 | 2.4 | 2.5 | 2.5 | 2.6 | 2.5 |
| autoregression, *p* = 8 * | 5.6 | 3.0 | 3.1 | 3.3 | 3.1 | 3.2 |
| autoregression, *p* = 32 * | 8.2 | 5.3 | 5.6 | 5.5 | 5.4 | 5.4 |
| sine waves, *k* = 1 | 2.8 | 2.0 | 2.0 | 2.5 | 2.0 | 2.1 |
| sine waves, *k* = 2 | 6.8 | 4.0 | 4.2 | 4.8 | 4.2 | 4.3 |
| sine waves, *k* = 4 | 26.1 | 17.0 | 19.5 | 15.9 | 20.4 | **14.1** |
| sine waves, *k* = 8 * | 82.3 | 64.2 | 71.9 | 55.7 | 75.0 | **52.1** |
| nonlinear, *c* = 1 | 17.5 | 5.4 | 5.8 | 5.9 | 5.5 | 5.4 |
| nonlinear, *c* = 2 | 30.5 | 11.2 | 11.6 | 12.0 | 11.5 | 11.6 |
| nonlinear, *c* = 4 * | 38.3 | 18.9 | 19.3 | 19.7 | 19.2 | 19.3 |
| nonlinear, *c* = 8 * | 47.9 | 30.2 | 30.4 | 31.9 | 30.1 | 31.0 |

![Figure 1](../results/synthetic/figures/passes.png)

*Figure 1. Gap to the ideal forecast against the number of passes at test time, for Chronos-2-small
fine-tuned on synthetic series. Lines are the mean of two seeds, and the shaded bands span them.
The y-axis is cut off above the looped models. Lines that leave the plot at the top keep rising; on
eight sine waves they reach 205–236% at K = 6. Five and six passes were not used in training.*

**Fine-tuning on synthetic series.** This helps every model, including on levels it never saw
(Table 2). With one pass, the plain fine-tune reduces the gap on eight sine waves from 82% to 64%,
and on nonlinear series of strength 4 from 38% to 19%. This is mostly expected, because the training
series come from two of the three test families. The autoregressions, which are not in the training
data, improve as well (from 8.2% to 5.3% at *p* = 32). For the plain fine-tune, extra passes still
hurt badly: with
four passes its gap on eight sine waves is 150% (Figure 1).

**Extra passes help on sine waves.** For both looped models, the gap on sine waves falls over the
first three or four passes and rises again with the fifth and sixth, which were not used in
training. The model with a loss after every pass goes:
* from 20.4% to 13.9% at three passes on four waves;
* from 75.0% to 52.1% at four passes on eight waves.

The best number of passes is thus three for four waves and four for eight. This hints that the
harder problem makes use of more passes, within the range used in training.

**Comparison with the plain model of the same size.** Table 3 compares each looped model with
four passes against the plain fine-tune with one pass, at the same seed. *K* = 4 is the largest
number of passes used in training, fixed in advance.
* **Sine waves.** On eight waves, the model with a loss after every pass has a 7.1% and 7.6% lower
  error than the plain model (two seeds), and the model with a random number of passes 5.1% and
  5.2% lower. On four waves the reductions are smaller (2.4–2.6% and 0.8–1.0%).
* **Other tasks.** On one and two waves, the autoregressions and the nonlinear series, the looped
  models are equal or slightly worse, by up to 1.5% on nonlinear series of strength 8.

*Table 3. Change in error (%) of the looped models with four passes against the plain fine-tune
with one pass, same seed, with 95% intervals over series. Negative values favour the looped
model. "Random passes": looped, random number of passes; "every pass": looped, loss after every
pass.*

| Task | Random passes, seed 0 | Random passes, seed 1 | Every pass, seed 0 | Every pass, seed 1 |
|---|---|---|---|---|
| sine waves, *k* = 2 | +0.8 [+0.4, +1.1] | +0.8 [+0.5, +1.1] | +0.2 [−0.0, +0.5] | +0.2 [−0.1, +0.4] |
| sine waves, *k* = 4 | −1.0 [−1.8, −0.2] | −0.8 [−1.7, −0.0] | −2.6 [−3.4, −1.8] | −2.4 [−3.2, −1.6] |
| sine waves, *k* = 8 * | −5.1 [−6.4, −3.8] | −5.2 [−6.7, −3.9] | −7.1 [−8.4, −5.8] | −7.6 [−8.9, −6.4] |
| nonlinear, *c* = 4 * | +0.6 [+0.2, +1.1] | +0.6 [+0.1, +1.1] | +0.5 [+0.0, +1.0] | +0.1 [−0.4, +0.6] |
| nonlinear, *c* = 8 * | +1.1 [+0.6, +1.6] | +1.5 [+1.0, +2.1] | +0.6 [+0.2, +1.0] | +0.7 [+0.2, +1.1] |
| autoregression, *p* = 32 * | +0.2 [−0.0, +0.4] | +0.2 [+0.0, +0.4] | +0.2 [−0.0, +0.3] | +0.0 [−0.1, +0.2] |

**The looped models rely on their extra passes.** With only one pass they are worse than the plain
fine-tune on four and eight sine waves, by 2.0–6.6%. On these tasks the model with a loss after
every pass is the worst of the three at *K* = 1, which fits the small weight (0.1) its training
gives to the first pass. Its training loss over the last 500 steps also fell from the first pass to the second and
third, but not further:
* seed 0: 2.677, 2.648, 2.648 and 2.653 after passes 1–4;
* seed 1: 2.711, 2.685, 2.682 and 2.686.

**Training cost.** The looped models also cost more to train:

| Training | Time per run (2,000 steps) | Layer computations per step |
|---|---|---|
| plain fine-tune | 9–11 min | 6 |
| looped, random number of passes | 12 min | 9 on average |
| looped, loss after every pass | 48–50 min | 36 |

In the last case each step runs the model with 1, 2, 3 and 4 passes. Our implementation recomputes
the earlier passes in each of these runs; computing them once would need 18 layer computations per
step, still three times as many as the plain model. All models saw the same number of training
windows (64,000). A plain model trained for as long might narrow the gap; we did not test this. That
the looped
models are worse than the plain one with a single pass suggests that their advantage comes from the
passes themselves, not from better-trained weights.

## 5 Discussion

Extra passes helped on sums of sine waves, the same tasks on which removing a layer from Chronos-2
hurt most in part 1. With a loss after every pass, the gain grew with difficulty: none for one or
two waves, 2.4–2.6% for four and 7.1–7.6% for eight. It also held on a level never seen in
training. This is the pattern one would hope to see from looping: more computation helps more on
harder instances of the same problem. A plausible
reading is that separating several overlapping waves is a task that improves with repeated
refinement, but our experiments do not show what the extra passes compute.

On the nonlinear series, extra passes did not help, even though the gap to the ideal forecast is
large. Several observations suggest that this gap does not come from too little computation:
* A linear fit to each series' own input beats every model.
* Removing a layer costs little.
* The shortfall lies mostly in the first forecast steps.

One possibility is that a patch-based model does not extract the exact short-range dependence of
these series from its input. More passes through the same layers would not change that.

Extra passes were useful only up to the number used in training. Beyond it the error rose again, so
the models did not learn a procedure that keeps improving the longer it runs.

The results also fit the earlier report. Without training, looping recovered at most a few percent
of the error on the hardest synthetic tasks and nothing reliable on real data. With training on
matching data, the gain on sine waves reached 7.6%. Whether real forecasting tasks contain problems of
this kind is open. If they mostly resemble the easier levels here, the earlier null result is what
one would expect.

**Limitations.**
* All results are on synthetic series. We have not tested whether a model trained this way loses or
  gains anything on real data.
* We used one small model, one repeated window, one learning rate, 2,000 training steps and two
  seeds. The two seeds agreed closely, typically within one percentage point of the gap.
* At test time, four passes cost twice the computation of one. We compared models of equal size,
  not equal computation.
* Training with a loss after every pass took several times more computation than the plain
  fine-tune.

## 6 Conclusion

On synthetic series with a known best forecast, Chronos-2 falls furthest short on sums of many sine
waves, the task that also depends most on its depth. Looping without training recovers only a small
part of that shortfall. When Chronos-2-small is fine-tuned with two layers repeated and a loss after
every pass, extra passes do improve its forecasts on sine waves: by 7.1–7.6% on eight waves, a level
it never saw, against a model of the same size fine-tuned without the loop. On autoregressions and
nonlinear series, extra passes bring no gain. Looping can therefore help a time-series model, but in
our experiments only after training with the loop, and only on the task that also depended most on
the model's depth.

## Appendix: Reproducing the results

```bash
uv run pytest tests
# part 1: build the test series (about 6 minutes) and evaluate both models and the earlier
# fine-tunes (Intel GPU environment, see README; about 45 minutes)
.venv-xpu/Scripts/python.exe experiments/exp08_synthetic.py
# part 2: six fine-tuning runs and their evaluation (Intel GPU, about 2.5 hours)
.venv-xpu/Scripts/python.exe experiments/exp09_synthetic_finetune.py
uv run python experiments/synthetic_tables.py   # all numbers in this report
uv run python experiments/make_figures.py
```

The synthetic families are defined in `src/tsfm_looping/synthetic.py`. Results for every model,
configuration and task, with intervals, are in `results/synthetic/summary.csv`. The fine-tuning logs,
including the training loss after every pass, are in `results/chronos-2-small/finetune/syn_*`. In
the code the strategies are called `naive` (plain repetition) and `euler` (small steps), and the
three ways of training are `syn_plain`, `syn_loop` and `syn_deep`.
