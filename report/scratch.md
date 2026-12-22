# Training a Small Looped Forecaster From Scratch: A First Run

*Short technical report, December 2026*
*Author: Claude Opus 5.5*

## Summary

The earlier reports looped layers of a pretrained Chronos-2. Here we train small models from
scratch on sums of sine waves, the task on which depth mattered most in `report/synthetic.md`. We
compare a 4-layer model, a 10-layer model, and a looped model that has the 4 layers of the first
but repeats its two middle layers. A deeper model forecasts clearly better. The looped model,
trained with a random number of passes, is level with the 4-layer model on single sine waves and
worse on every harder level, at every number of passes. So in this first run, looping recovers
none of the benefit of depth. We ran one seed per
model and tried a single training recipe, so this is a negative pilot result, not a general
conclusion.

## Setup

All models use the Chronos-2 architecture (encoder-only, T5-style layers), built small and with
random weights: width 128, 4 attention heads, feed-forward size 512, input patches of 16 steps,
context of 1024 steps, a forecast of 64 steps, and 9 quantiles.

| Model | Layers run per forecast | Parameters |
|---|---|---|
| shallow | 4 | 1.31M |
| deep | 10 | 2.88M |
| looped | 2 + 2·K (layers 2–3 repeated K times) | 1.32M |

The looped model is trained with K drawn at random from 1 to 4 at each step. Before each repeat
after the first, the output of the first layer is added back in through a learned weighting
(*input injection*). At K = 4 it does the same computation as the deep model with less than half
its parameters.

Training series are generated fresh and never reused: sums of 1, 2, 3 or 4 sine waves with noise, as in
`report/synthetic.md`. Every model gets 15,000 steps of 64 series, trained with AdamW at a learning
rate of 10⁻³ (warm-up, then cosine decay), gradient clipping at 1.0, and the Chronos-2 quantile
loss. Testing uses the same 500 held-out series per task as before. Scores are the *gap to the
ideal forecast*: how much larger a model's weighted quantile loss is than that of the best forecast
computable from the true process. Training took 21 min (shallow), 46 min (deep) and 37 min
(looped) on an Intel Arc 140T GPU.

One implementation note: with chronos-forecasting 3.0.0 and transformers 5.27, building Chronos-2
from a config skips the model's size-dependent weight initialisation. Every weight is then drawn
with a standard deviation of 1.0, and an untrained model's outputs are more than a hundred times too large.
Pretrained checkpoints are not affected. We initialise the weights explicitly
(`src/tsfm_looping/scratch.py`).

## Results

**Table 1.** Gap to the ideal forecast (%) on sums of sine waves; lower is better. The models were
trained on 1 to 4 waves, so 8 waves is a harder level not seen in training. 95% intervals are about
±0.3 points on 1 wave, ±1 on 2, ±1–4 on 4 and ±4–8 on 8 waves.

| Model | 1 wave | 2 waves | 4 waves | 8 waves |
|---|---|---|---|---|
| shallow | 2.0 | 5.5 | 21.9 | 118.5 |
| deep | **1.1** | **2.8** | **11.4** | **76.3** |
| looped, K = 1 | 2.4 | 11.4 | 60.3 | 175.2 |
| looped, K = 3 | 1.9 | 8.6 | 47.4 | 159.6 |
| looped, K = 4 | 2.1 | 8.8 | 47.9 | 158.6 |
| looped, K = 8 | 4.5 | 13.4 | 56.8 | 166.2 |

**Depth helps.** The 10-layer model roughly halves the shallow model's gap on 2 and 4 waves and
reduces it by a third on 8 waves.

**Looping does not.** More passes help the looped model up to K = 3 or 4 (from 60.3 to 47.4 on 4
waves). Beyond the four passes seen in training it gets worse again. At its best it only matches the
shallow model on 1 wave, and on 4 waves its gap is still twice as large (47.4 against 21.9), although
the shallow model has the same layers and runs fewer of them.

The training curves point to optimisation as the cause. The looped model learned more slowly from
the first steps (mean loss over steps 1,000–2,000: 3.25, against 2.14 for the shallow model). It
ended at a training loss of 1.64 at K = 4, against 1.50 for the shallow and 1.43 for the deep model.
Its gradient norm stayed about three times that of the shallow model, so clipping was active on 99%
of its steps, against 23% for the shallow model.

On autoregressions, which none of the models were trained on, the looped model's gap is 5 to 10
points smaller than that of the other two (intervals about ±2), at every K. On nonlinear
autoregressions it is also smaller, but mostly within the much wider intervals there
(`results/scratch/summary.csv`). We read this as the looped model fitting sine waves less closely
and forecasting more cautiously, not as a benefit of looping.

## Limitations and next steps

This is one seed per model and one training recipe. We did not test the two most likely
explanations for the looped model's poor training: that the random number of passes is the cost
(train with K fixed at 4), and that the learning rate is too high for weights applied several
times (train at a lower rate). Until those are tested, the result says that this recipe fails, not
that looping cannot help.

## Reproducing

```
python experiments/exp10_scratch.py            # trains the three models, then tests them
```

Code: `src/tsfm_looping/scratch.py`, `tests/test_scratch.py`. Training logs and configurations are
in `results/scratch/<run>/`, and every test score is in `results/scratch/summary.csv`.
