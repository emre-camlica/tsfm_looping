# Looping Chronos-2: Repeating Layers of a Time-Series Foundation Model With and Without Training

*Technical report, December 2026*
*Author: Claude Opus 5.5*

## Abstract

Looped transformers apply the same group of layers several times, which adds depth without adding
parameters. Recent work reports that even a frozen, pretrained language model can benefit from
repeating some of its middle layers at inference time, provided each repetition applies only a
fraction of the layers' update instead of the full update. We test whether this carries over to
time-series foundation models, using Chronos-2 (120M parameters, 12 layers) on the 27 tasks of
Chronos Benchmark II, none of which the model was trained on. Repeating a single layer or a group of
layers makes the hidden state converge to a fixed point, a state that the layers no longer change,
but the forecasts get worse the closer they get to it: repeating the four middle layers raises the
weighted quantile loss (WQL) by 10% with two passes and by 125% with eight. Applying the update in
small steps keeps the forecasts nearly unchanged. Of 69 looped configurations, the best on the
development tasks improved WQL by 1.7%, but none of the five best kept a reliable gain on datasets
that were not used to choose them, and the configuration recommended for language models was
slightly worse (+0.8% WQL, 95% CI [+0.1, +1.6]). In a small pilot experiment we then fine-tuned
Chronos-2-small with two of its layers repeated a random number of times. Training made the
repetition far less harmful (+9% WQL with four passes instead of +45%), but every additional pass
still reduced accuracy, and the looped models were not better than models fine-tuned without
looping. Two fine-tuning runs that differed only in their random seed differed by about 5%. For
Chronos-2, repeating layers does not make the forecasts more accurate.

## 1 Introduction

A looped transformer runs one group of layers several times in a row, so that the depth of the
network can be chosen at inference rather than being fixed at training. Trained this way from the
start, looped models learn iterative algorithms from examples more reliably than standard
transformers (Yang et al., 2024), and recent work on looped language models studies which layers to
repeat, how to feed the original input back in at each pass, and how to use the state that the
passes converge to (Huang et al., 2026a; 2026b). Behind this lies an older observation: when the same
layers are applied over and over, the hidden state tends to converge to a fixed point, a state that
the layers no longer change, and this state can be computed directly instead of by running the
layers many times (Bai et al., 2019).

A more recent question is whether repetition can be added to a model that was *not* trained for it.
Chen et al. (2026) repeat a window of consecutive middle layers of frozen language models. They find
that simply running the window again usually hurts, and they propose a different way of repeating
it. A residual layer computes *x* + *F*(*x*): it adds an update *F*(*x*) to its input. Chen et al.
read this as one step of Euler's method, the simplest numerical method for solving a differential
equation. Running the layer again in full then takes further steps and carries the state beyond the
point the network was trained to reach. They instead split the one step into *K* smaller steps,
each adding 1/*K* of the update, so that the state covers the same distance but along a more finely
computed path. With this change they report improvements for language models from seven families,
for example 2.6 points on MMLU-Pro for Qwen3-4B-Instruct. Dr.LLM (Heakl et al., 2026) takes a related
route and trains a small router that decides, for each layer of a frozen model, whether to skip it,
run it once or run it twice.

Time-series foundation models are an interesting test case for this idea. Models such as Chronos-2
(Ansari et al., 2025) forecast series from datasets they were never trained on (zero-shot). They
are small encoder-only transformers that cut the input series into short segments (patches) and
treat each segment as a token. They do not reason in steps, and the usual ways to spend more compute
on them are averaging several forecasts or using a longer input. Whether extra depth helps them is
an open question, and a cheap one to answer, because a trained model can be looped without any
further training.

We study three questions on Chronos-2:

1. When a window of layers of a pretrained forecasting model is repeated, does the hidden state
   converge to a fixed point?
2. Does looping without training (plain repetition, or repetition in small steps) improve zero-shot
   forecasts, and does any improvement hold on datasets that were not used to choose it?
3. If the model is briefly fine-tuned with a repeated window, does it learn to use the extra passes?

The answer to the first question is yes; the answer to the other two, at the scale we could test, is
no. The code, results and figures are in this repository.

## 2 Method

### 2.1 Models

Chronos-2 is an encoder-only transformer. Each input series is rescaled, split into patches of 16
time steps, and each patch is turned into a vector (a token). Each of the 12 layers applies
attention over the time steps of a series, attention across related series that are forecast
together, and a feed-forward network; each of these adds its result to its input (a residual
connection). A final output layer turns the last hidden states into forecasts at several quantiles.
The model accepts up to 8,192 past time steps. For the main experiments we used the public
checkpoint `amazon/chronos-2` (120M parameters, hidden size 768). For fine-tuning we used the smaller
`autogluon/chronos-2-small` (28M parameters, 6 layers, hidden size 512). In all our tasks each series
is forecast on its own, so the attention across series has nothing to combine.

### 2.2 Ways of repeating a window

A *window* [*a*, *b*] is a run of consecutive layers, from layer *a* to layer *b*. Let *g* be the
function computed by these layers in order, applied to the hidden state *x*₀ that enters layer *a*,
and let *F*(*x*) = *g*(*x*) − *x* be the change the window makes to its input. We compare three ways
of using *g* more than once:

* **Repeat** (naive looping in Chen et al., 2026): *x*ₖ₊₁ = *g*(*x*ₖ), *K* times. Each pass applies
  the full update. In the differential-equation view, this runs the equation *K* times as long as
  the network was trained for.
* **Small steps** (Euler in Chen et al.): *x*ₖ₊₁ = *x*ₖ + *F*(*x*ₖ)/*K*, *K* times. Each pass applies
  1/*K* of the update, so the *K* passes together cover the same span as one pass of the original
  network, in smaller steps.
* **Averaged** (RK-anchor in Chen et al., Algorithm 3): ½·*g*(*x*₀) + ½·*S*(*x*₀), where *S* is the
  result of the small steps above. This is the average of the window's normal output and the
  small-step result (β = 0.5 in their notation).

With *K* = 1 all three give the original model. A window of several layers is always repeated as a
whole. We implemented this by temporarily swapping the model's list of layers for a looped version
that uses the same weights, so Chronos-2's own code is unchanged. Unit tests check three things:
that *K* = 1 reproduces the original forecasts (relative tolerance 10⁻⁴); that the layers do not
overwrite their input, since the small-step update needs both *x*ₖ and *g*(*x*ₖ); and that the
original model is restored afterwards. We measure cost as the number of layer evaluations relative
to the original model. For example, small steps with *K* = 3 on one of 12 layers cost
14/12 ≈ 1.17 times as much.

For the layer-edit experiment we also ran the model with one layer skipped or run twice, which are
the decisions Dr.LLM's router makes.

### 2.3 Benchmark, metrics and protocol

We use Chronos Benchmark II, the 27-task zero-shot benchmark introduced with the original Chronos
models (Ansari et al., 2024), with the task definitions of the fev library (Shchur et al., 2025).
In each task the last *H* steps of every series are hidden and must be forecast. This *H*, the
forecast horizon, is between 4 and 56; there is one forecast per series. We report two errors, both
as implemented in fev:

* the mean absolute scaled error (MASE), which measures the error of the median forecast relative to
  that of a simple seasonal forecast;
* the weighted quantile loss (WQL), which scores the forecast quantiles 0.1, …, 0.9 and therefore the
  whole forecast distribution.

For each task we divide the error of a looped configuration by the error of the original model on
the same series, and average these ratios over tasks (geometric mean). Values below 1 mean that
looping helps. Where we give uncertainty, it is a 95% confidence interval obtained by resampling the
tasks with replacement 10,000 times (bootstrap).

All experiments ran on a laptop. The experiments without training ran on the CPU (Intel Core Ultra 9
285H, 16 threads). The fine-tuning pilot ran on the laptop's integrated Intel Arc 140T GPU, using
Intel's GPU support in PyTorch; its forecasts agree with those on the CPU to a relative difference of
about 10⁻⁷. To keep the run time manageable we evaluated a fixed random subset of at most 64 series
per task. For tasks with very long series we kept only as many of these series as fit into 65,536
input time steps in total, but at least 8. This gives 1,312 series over the 27 tasks; the tasks with
long series (traffic, weather, electricity, ETT, exchange rate, ERCOT) keep 5–8 series each
(Appendix B). Every configuration is evaluated on exactly the same series. As a check that the
evaluation code works, we compared the original Chronos-2 with the seasonal-naive baseline, which
repeats the last observed season. On all 27 tasks (up to 128 series per task, full input length),
Chronos-2's WQL is 0.579 times and its MASE 0.759 times that of the baseline, that is 42% and 24%
lower.

Choosing the best of many configurations on the same tasks it is scored on overstates the gain.
We therefore split the benchmark by dataset. The 14 tasks at even positions in the benchmark file
form the development set, on which all configurations were compared and the best ones chosen. The
remaining 13 tasks form a test set, used only once and only for the chosen configurations
(Appendix B).

## 3 Looping Chronos-2 without training

### 3.1 Repeated windows converge

We repeated every single layer, the four middle layers [4–7] and all 12 layers for up to 16 passes
on the development tasks (up to 32 series per task). For each pass we recorded how much it changes
the state, ‖*g*(*x*ₖ) − *x*ₖ‖ / ‖*x*ₖ‖ (median over tokens). Figure 1 shows that this change falls
steadily in every case. For single layers it drops from 0.30–0.67 at the first pass to 0.07–0.11
after 16; the last layer starts much higher (2.85), as it makes the largest update in the network.
For the middle four layers it goes from 0.97 to 0.086, and for all 12 layers from 17.9 to 0.073.
Repeating a window of Chronos-2 therefore does not make the hidden state blow up; the changes shrink
with every pass. They shrink slowly, though: after 16 passes the state still changes by 7–11% per
pass.

![Figure 1](../results/chronos-2/figures/residual_traces.png)

*Figure 1. How much each pass changes the hidden state, ‖g(x) − x‖/‖x‖, when windows of Chronos-2
are repeated, on the development tasks. Left: each single layer (darker = later layer). Right: the
middle four layers and all 12 layers. Every curve falls steadily.*

### 3.2 Getting closer to the fixed point makes forecasts worse

Getting closer to this fixed point does not make the forecasts better (Table 1, Figure 2).
Repeating layer 6 increases WQL by 1.1% with two passes and by 16% with eight; for the middle four
layers the increase is 10% with two passes and 125% with eight. Small-step looping, which moves the
state as far as the original network does, barely changes with *K*: +0.3 to +0.5% for layer 6 and
+1.7 to +2.3% for layers 4–7. The small change that remains comes from replacing the one large step
the network was trained with by several smaller ones, and it makes the forecasts slightly worse.

*Table 1. Change in WQL / MASE (%) relative to the original model on the 14 development tasks.*

| Window | Strategy | K = 2 | K = 3 | K = 4 | K = 8 |
|---|---|---|---|---|---|
| layer 6 | repeat | +1.1 / +1.4 | +3.5 / +4.1 | +5.5 / +7.1 | +16.4 / +18.8 |
| layer 6 | small steps | +0.3 / +0.0 | +0.4 / +0.1 | +0.4 / +0.1 | +0.5 / +0.2 |
| layers 4–7 | repeat | +10.0 / +9.7 | +22.9 / +23.8 | +40.8 / +39.1 | +125.3 / +102.8 |
| layers 4–7 | small steps | +1.7 / +1.4 | +2.1 / +1.9 | +2.2 / +2.1 | +2.3 / +2.3 |

![Figure 2](../results/chronos-2/figures/k_scaling.png)

*Figure 2. Forecast error versus the number of passes K, for plain repetition and for small steps,
on layer 6 and on layers 4–7, development tasks.*

### 3.3 Which layers matter

Skipping or repeating a single layer (Figure 3) shows that the layers do very different amounts of
work. The first and the last layer are essential: skipping layer 0 raises MASE by 29% and WQL by
38%, and skipping layer 11 raises them by 64% and 116%. Running them twice is also costly (+12% /
+15% for layer 0, +30% / +32% for layer 11). Most of the layers in between, by contrast, can be
removed one at a time with little effect. Skipping any one of layers 2–10 changes WQL by between
−1.7% and +3.4%. Skipping layer 7 even improves WQL by 1.7% (on 11 of 14 tasks) while saving one
twelfth of the cost, which is as large as the best looping result below. Running a middle layer
twice never helped on MASE (+1.4% to +6.2%).

![Figure 3](../results/chronos-2/figures/layer_edits.png)

*Figure 3. Change in MASE and WQL when one layer of Chronos-2 is skipped (top) or run twice
(bottom), development tasks.*

### 3.4 All windows and strategies

We then tried windows of one layer at each of the 12 positions, and windows of two and four layers
starting at every second layer. Each window was run with plain repetition (*K* = 2), small steps
(*K* = 3) and averaging (*K* = 3), giving 69 looped configurations in total (Figure 4). None of the
23 configurations with plain repetition improved WQL (best +0.1%, median +6.5%). The two small-step
strategies changed the error little. Their median change was +0.4% (small steps) and +0.1%
(averaged), and windows that do not include the first or last layer stayed within −1.7% to +2.1%.
Windows containing layer 0 were harmful under every strategy (+3% to +38%). Multi-layer windows
ending at layer 11 were harmful with plain repetition and small steps (+5% to +28%), but not with
averaging, which keeps half of the window's normal output. Five small-step and six averaged
configurations improved WQL on the development tasks. The best three were:

* small steps on layer 10 (−1.7% WQL, −0.4% MASE);
* averaged on layer 10 (−0.9%, −0.3%);
* small steps on layers 8–9 (−0.8%, −1.1%).

Unlike in the language models of Chen et al. (2026), the windows that responded best are late
layers rather than middle ones.

![Figure 4](../results/chronos-2/figures/loop_sweep_WQL.png)

*Figure 4. WQL change (%) for every looped window on the development tasks; rows are window sizes,
columns the first layer of the window. Colours are capped at ±5%; the numbers give the exact values.
Windows of two and four layers were only run starting at even layers. The MASE version is in
`results/chronos-2/figures/loop_sweep_MASE.png`.*

### 3.5 Test on datasets not used for selection

We ranked the development results by the average of the log MASE and log WQL ratios, took the five
best configurations, and evaluated them once on the 13 test tasks. We also evaluated the
configuration that Chen et al. (2026) recommend for language models: averaged looping of the middle
four layers with *K* = 3, which was fixed before we saw any data. Table 2 and Figure 5 show the
result. The development gains did not carry over. The best development configuration, small steps
on layer 10, changed test WQL by −0.2% (95% CI [−1.7, +0.9]) and test MASE by +0.6% [−0.5, +1.4].
Only small steps on layer 8 was ahead on both test metrics, by 0.3–0.4%, and it had been the weakest
of the five on the development tasks. Among 12 comparisons (six configurations, two metrics), one
interval just excluding zero by chance would not be surprising, so we do not read this as evidence
of an effect. The configuration recommended for language models was slightly but consistently worse,
on development (+1.0% WQL) and test (+0.8% WQL [+0.1, +1.6], +0.7% MASE [+0.3, +1.1]), at 1.67 times
the cost.

*Table 2. Chosen configurations on the 13 test tasks: change (%) relative to the original model
with 95% bootstrap intervals over tasks, and the number of tasks on which WQL improved.*

| Configuration | Cost | Dev WQL | Test WQL | Test MASE | WQL wins |
|---|---|---|---|---|---|
| Averaged, layers 4–7, K = 3 (recipe of Chen et al.) | 1.67× | +1.0 | +0.8 [+0.1, +1.6] | +0.7 [+0.3, +1.1] | 4/13 |
| Small steps, layer 10, K = 3 | 1.17× | −1.7 | −0.2 [−1.7, +0.9] | +0.6 [−0.5, +1.4] | 5/13 |
| Small steps, layers 8–9, K = 3 | 1.33× | −0.8 | +1.1 [+0.1, +2.2] | +0.1 [−0.7, +0.9] | 4/13 |
| Averaged, layer 10, K = 3 | 1.17× | −0.9 | −0.2 [−0.9, +0.4] | +0.2 [−0.3, +0.6] | 7/13 |
| Averaged, layers 8–9, K = 3 | 1.33× | −0.5 | +0.6 [+0.0, +1.2] | +0.0 [−0.4, +0.5] | 5/13 |
| Small steps, layer 8, K = 3 | 1.17× | +0.0 | −0.4 [−1.1, +0.1] | −0.3 [−0.6, −0.0] | 8/13 |

![Figure 5](../results/chronos-2/figures/holdout.png)

*Figure 5. The chosen configurations on the development tasks (where they were chosen) and on the
test tasks, with 95% bootstrap intervals for the test results.*

## 4 Fine-tuning with a repeated window

### 4.1 Setup

Looping without training asks a network to process hidden states it never saw during training. The
looped models that do benefit from extra passes are trained with the loop (Yang et al., 2024; Huang
et al., 2026a). We therefore ran a small pilot experiment in which Chronos-2-small is fine-tuned with
its middle window, layers 2–3 of 6, repeated plainly. At every training step the number of passes
is drawn at random from {1, 2, 3, 4}, so that one set of weights is trained to work with any number
of passes (steps with *K* = 1 are ordinary training steps). A third variant adds input injection
(Huang et al., 2026a): from the second pass on, the window's original input *e* is added back to the
state, *z* ← *z* + δ ⊙ *W*ᵢₙ*e*, where δ is a learned scale and *W*ᵢₙ a learned matrix. We start δ
at zero and *W*ᵢₙ at the identity, so training starts from plain repetition and *K* = 1 is always
the original model. To separate the effect of looping from the effect of fine-tuning itself, every
looped run has a control that is fine-tuned in the same way but without the loop.

All runs use 2,000 steps of AdamW with batches of 32 series. The learning rate is 10⁻⁵ for the
pretrained weights (rising over the first 100 steps, then falling linearly to zero) and 10⁻³ for the
injection parameters. Gradients are clipped at norm 1, inputs are up to 2,048 steps long and the
horizon is 64 steps. Batches are built with the data loader that Chronos-2 itself was trained with.
The training data are 45,000 TSMixup and 5,000 KernelSynth series, one file of each from the public
Chronos training corpus (Ansari et al., 2024), which contains none of the benchmark datasets. One run
processes at most about 8.4 million tokens (patches) and took 13–22 minutes on the integrated GPU.
We trained the control and the looped model with two seeds each and the injection variant with one.
Every model, including the pretrained one, was then evaluated with *K* = 1, …, 6 on all 27 tasks.
We repeated the evaluation on two independent random samples of series, to see how much the scores
change just from which series are picked. Scores are relative to the pretrained model with *K* = 1
on the same sample.

### 4.2 Results

*Table 3. Chronos-2-small: change in WQL and MASE (%) relative to the pretrained model with K = 1,
averaged over the two series samples (27 tasks each). K is the number of passes through layers 2–3
at test time; the looped models were trained with K between 1 and 4.*

| Model | WQL, K = 1 | K = 2 | K = 4 | K = 6 | MASE, K = 1 | K = 4 |
|---|---|---|---|---|---|---|
| pretrained | 0.0 | +13.1 | +44.9 | +85.3 | 0.0 | +33.2 |
| plain fine-tune, seed 0 | +0.2 | +8.6 | +35.5 | +70.0 | −0.2 | +25.9 |
| plain fine-tune, seed 1 | +5.4 | +16.1 | +47.8 | +82.1 | +2.4 | +32.9 |
| looped fine-tune, seed 0 | +1.9 | +4.1 | +8.8 | +15.4 | +1.3 | +5.8 |
| looped fine-tune, seed 1 | +3.3 | +4.2 | +9.4 | +17.5 | +2.2 | +6.9 |
| looped + injection, seed 0 | +2.8 | +5.1 | +9.2 | +14.3 | +1.8 | +6.0 |

![Figure 6](../results/chronos-2-small/figures/finetune_k.png)

*Figure 6. Forecast error of Chronos-2-small versus the number of passes at test time, for the
pretrained model, the plain fine-tunes and the looped fine-tunes. Lines are averages over the two
series samples and the shaded bands span them. K = 5 and 6 were never used in training.*

Fine-tuning with the loop clearly changed how the model reacts to it (Table 3, Figure 6). With four
passes WQL rose by about 9%, instead of 45% for the pretrained model and 36–48% for the plain
fine-tunes. With five and six passes, which the looped models never saw in training, the error grew
gradually instead of jumping (+14–18% with *K* = 6, against +85%). The model therefore quickly
learns to tolerate the repeated layers.

But extra passes never improved the forecasts: for every looped model, accuracy was best with
*K* = 1 and fell with each additional pass. We compared *K* = 2 with *K* = 1 for the same weights over the 54 pairs of
task and series sample. WQL rose by 2.1% (95% CI [+0.6, +3.9]) and 0.8% [−0.4, +2.0] for the two
seeds, and by 2.2% [+0.8, +3.8] with injection. MASE rose in all three cases, with intervals above
zero (+0.9% to +1.4%). Compared with the plain fine-tune of the same seed at *K* = 1, the looped
models were not consistently better or worse: WQL +1.8% [−0.6, +4.2] for seed 0 and −2.0%
[−4.0, −0.0] for seed 1. The training loss tells the same story: over the last 500 steps it was about
equal for all numbers of passes (2.82–2.97 for seed 0, with no ordering by *K*).

Input injection made no measurable difference. Its learned scale stayed small (mean |δ| = 0.016,
largest entry 0.12), and the results were within about 1% of plain looping at every *K* (with
*K* = 1, +0.9% [−0.6, +2.6]; with *K* = 4, +0.4% [−1.2, +2.1]).

### 4.3 How large is the noise?

The pilot also shows how small a difference this evaluation can detect. The same model scored on
the two independent series samples differed by 0.6 to 4.5 percentage points of relative WQL. Two
seeds of the same plain fine-tune differed by 5.2% in WQL [+2.0, +8.8]. The seed-1 fine-tune was
5.4% worse than the pretrained model it started from [+2.7, +8.5], whereas the seed-0 fine-tune was
unchanged (+0.2%). Differences of 1–2%, the size of every gain we found without training, are
therefore below what this setup can tell apart from chance. The intervals in this and the previous
section resample the 54 pairs of task and sample as if they were independent, although each task
appears twice, so they are somewhat too narrow.

## 5 Discussion

Three observations fit together. First, the layers of Chronos-2 do very different amounts of work.
The first and last layers do work that nothing else in the network can replace, presumably building
the representation from the patches and preparing the output. Most of the layers in between make
small updates, and removing any one of layers 2–10 costs at most a few percent. Second, repeated
windows converge, so the fixed point can be reached, but it is not the state the following layers
were trained to receive. Moving towards it by plain repetition presumably gives the following layers
inputs unlike any they saw in training, and the error grows with the number of passes. Third,
small-step looping avoids this, because the state moves only as far as in the original network. But
the network was trained to cover that distance in one step per layer. Splitting the step into
smaller ones computes something slightly different, not something better, and in Chronos-2 the
difference is neutral to slightly harmful.

Why this differs from the language models studied by Chen et al. (2026) is a matter of speculation.
Their gains were measured on knowledge and reasoning benchmarks. In looped language models trained
from scratch, how the loop is designed matters most on tasks that need multi-step reasoning or long
context (Huang et al., 2026a). A zero-shot forecaster mainly has to recognise and continue patterns
in a short input, which a 12-layer encoder may already do with depth to spare. That the late layers
8–10, rather than the middle layers, responded best to small-step looping also suggests that the
analogy between the two kinds of model is loose.

The fine-tuning pilot is deliberately small. Looped language models that benefit from extra passes
are trained with the loop from the start and on hundreds of billions of tokens. Our short
fine-tuning saw at most about 8 million tokens on a 28M-parameter model, with one window, one
learning rate and no tuning. It shows that a pretrained forecaster quickly learns to tolerate a loop,
and that a short fine-tuning does not teach it to benefit from one. It cannot rule out that much
longer training with the loop would, although nothing in the curves points that way: each extra
pass still made the forecasts worse.

Further limitations apply to the whole study. We evaluated a subset of series per task and one
forecast per series. This leaves a noise level of a few percent, larger than the effects we were
looking for. We tested a single model family, whose two members are both encoder-only and
patch-based. The results may differ for decoder-only forecasters such as TimesFM or for newer models
such as Chronos-3. The learned injection scale stayed close to zero, so input injection was barely
used in our pilot and remains untested in any meaningful sense.

In practical terms, repeating layers is not a cheap way to make Chronos-2 more accurate. If one
wants to trade cost against accuracy, removing one middle layer is about as good as the best loop we
found, and it makes the model cheaper rather than more expensive.

## 6 Conclusion

We repeated windows of layers of the time-series foundation model Chronos-2, both without training
and after a short fine-tuning. Repeated windows converge to fixed points, yet the forecasts get worse
as they do. Applying the update in small steps, as proposed for language models, is safe but brings
no gain that holds on datasets not used for selection, and the configuration recommended for
language models is slightly worse than not looping. Fine-tuning Chronos-2-small with a repeated
window makes extra passes nearly harmless but not useful, and it is not better than fine-tuning
without the loop. Within the variation we measured, up to 4.5% from the choice of series and about
5% from the training seed, we found no setting in which spending more depth at inference improved
zero-shot forecasts.

## References

Ansari, A. F., Stella, L., Turkmen, C., Zhang, X., Mercado, P., Shen, H., Shchur, O., Rangapuram,
S. S., Pineda Arango, S., Kapoor, S., Zschiegner, J., Maddix, D. C., Mahoney, M. W., Torkkola, K.,
Gordon Wilson, A., Bohlke-Schneider, M., and Wang, Y. (2024). Chronos: Learning the language of time
series. *Transactions on Machine Learning Research*.

Ansari, A. F., Shchur, O., Küken, J., Auer, A., Han, B., Mercado, P., Rangapuram, S. S., Shen, H.,
Stella, L., Zhang, X., et al. (2025). Chronos-2: From univariate to universal forecasting.
arXiv:2510.15821.

Bai, S., Kolter, J. Z., and Koltun, V. (2019). Deep equilibrium models. *Advances in Neural
Information Processing Systems 32*. arXiv:1909.01377.

Chen, L., Li, J., Liang, C., Lao, N., and Liu, Q. (2026). Training-free looped transformers.
arXiv:2605.23872.

Heakl, A., Gubri, M., Khan, S., Yun, S., and Oh, S. J. (2026). Dr.LLM: Dynamic layer routing in
LLMs. *International Conference on Learning Representations*. arXiv:2510.12773.

Huang, B., Shi, C., Chen, J., Wen, S., Liu, Z., Xing, E., and Ma, X. (2026a). Towards looped models
done right, Part I: Topology, input injection, recurrent-state design. arXiv:2610.23036.

Huang, B., Shi, C., Chen, J., Wen, S., Liu, Z., Xing, E., and Ma, X. (2026b). Towards looped models
done right, Part II: Rethinking at fixed points. arXiv:2610.06833.

Shchur, O., Ansari, A. F., Turkmen, C., Stella, L., Erickson, N., Guerron, P., Bohlke-Schneider, M.,
and Wang, Y. (2025). fev-bench: A realistic benchmark for time series forecasting. arXiv:2509.26468.

Yang, L., Lee, K., Nowak, R. D., and Papailiopoulos, D. (2024). Looped transformers are better at
learning learning algorithms. *International Conference on Learning Representations*.
arXiv:2311.12424.

## Appendix A: Reproducing the results

```bash
uv sync
uv run pytest tests
# experiments without training on Chronos-2 (CPU, about 80 minutes)
uv run python experiments/exp04_fixed_point.py --max-series 64 --max-points 65536 --trace-series 32
uv run python experiments/exp02_layer_edits.py --max-series 64 --max-points 65536
uv run python experiments/exp03_loop_sweep.py --max-series 64 --max-points 65536
uv run python experiments/exp05_holdout.py --max-series 64 --max-points 65536
# fine-tuning pilot on Chronos-2-small (Intel GPU environment, see README; about 90 minutes)
.venv-xpu/Scripts/python.exe experiments/exp06_looped_finetune.py
.venv-xpu/Scripts/python.exe experiments/exp07_finetune_eval.py
uv run python experiments/make_figures.py
```

Per-task results are in `results/chronos-2/*.csv` and `results/chronos-2-small/finetune/`. In the
code and the result files the three strategies are called `naive` (repeat), `euler` (small steps)
and `rk_anchor` (averaged), after Chen et al. (2026).

## Appendix B: Tasks

Horizon *H*, number of series evaluated (out of the total in the dataset) for the first series
sample, and the split used in Section 3.

| Task | Split | H | Series |
|---|---|---|---|
| monash_traffic | dev | 24 | 8 / 862 |
| monash_australian_electricity | test | 48 | 5 / 5 |
| ercot | dev | 24 | 8 / 8 |
| ETTm | test | 24 | 8 / 14 |
| ETTh | dev | 24 | 8 / 14 |
| exchange_rate | test | 30 | 8 / 8 |
| nn5 | dev | 56 | 64 / 111 |
| monash_nn5_weekly | test | 8 | 64 / 111 |
| monash_weather | dev | 30 | 8 / 3,010 |
| monash_covid_deaths | test | 30 | 64 / 266 |
| monash_fred_md | dev | 12 | 64 / 107 |
| m4_quarterly | test | 8 | 64 / 24,000 |
| m4_yearly | dev | 6 | 64 / 23,000 |
| dominick | test | 8 | 64 / 100,014 |
| m5 | dev | 28 | 41 / 30,490 |
| monash_tourism_monthly | test | 24 | 64 / 366 |
| monash_tourism_quarterly | dev | 8 | 64 / 427 |
| monash_tourism_yearly | test | 4 | 64 / 518 |
| monash_car_parts | dev | 12 | 64 / 2,674 |
| monash_hospital | test | 12 | 64 / 767 |
| monash_cif_2016 | dev | 12 | 64 / 72 |
| monash_m1_yearly | test | 6 | 64 / 181 |
| monash_m1_quarterly | dev | 8 | 64 / 203 |
| monash_m1_monthly | test | 18 | 64 / 617 |
| monash_m3_monthly | dev | 18 | 64 / 1,428 |
| monash_m3_yearly | test | 6 | 64 / 645 |
| monash_m3_quarterly | dev | 8 | 64 / 756 |
