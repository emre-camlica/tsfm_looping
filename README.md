# Looping time-series foundation models

Experiments on **looping** (re-applying a block of transformer layers several times) in
pretrained time-series foundation models (TSFMs), starting with
[Chronos](https://github.com/amazon-science/chronos-forecasting).

The guiding question comes from the LLM literature (see [papers/](papers/README.md)):
can a frozen TSFM forecast better when a part of its layer stack is iterated at
inference time, and what changes when looping is trained in?

## Status

Work in progress. Setup and first experiments are being added.
