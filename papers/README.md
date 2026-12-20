# Reference papers

The PDFs are kept locally in this folder but are not committed (see `.gitignore`).

| Paper | Link | Relevance to this project |
|---|---|---|
| Bai, Kolter, Koltun. *Deep Equilibrium Models.* NeurIPS 2019 | [arXiv:1909.01377](https://arxiv.org/abs/1909.01377) | Hidden states of weight-tied stacks converge to fixed points; motivates measuring `‖g(x) − x‖` and fixed-point solvers for looped blocks. |
| Yang, Lee, Nowak, Papailiopoulos. *Looped Transformers are Better at Learning Learning Algorithms.* ICLR 2024 | [arXiv:2311.12424](https://arxiv.org/abs/2311.12424) | Trains looped transformers end-to-end (input injection, loop-count curriculum); a template for *trained* looping. |
| Heakl et al. *Dr.LLM: Dynamic Layer Routing in LLMs.* ICLR 2026 | [arXiv:2510.12773](https://arxiv.org/abs/2510.12773) | Per-layer skip / execute / repeat routers on a frozen model, supervised by MCTS-found paths. |
| Chen, Li, Liang, Lao, Liu. *Training-Free Looped Transformers.* 2026 | [arXiv:2605.23872](https://arxiv.org/abs/2605.23872) | Loops a mid-stack window of a frozen checkpoint at inference with damped / Runge–Kutta sub-steps. The main template for the first experiments here. |
| Huang et al. *Towards Looped Models Done Right, Part I: Topology, Input Injection, Recurrent-State Design.* 2026 | [arXiv:2610.23036](https://arxiv.org/abs/2610.23036) | Prelude → recurrent block → coda ("Huginn-style") design with input injection beats full-stack looping. |
| Huang et al. *Towards Looped Models Done Right, Part II: Rethinking at Fixed Points.* 2026 | [arXiv:2610.06833](https://arxiv.org/abs/2610.06833) | Fixed-point view of looped models: truncated backprop, learned depth prior, orthogonal input injection. |
