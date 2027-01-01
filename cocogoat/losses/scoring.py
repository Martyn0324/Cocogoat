"""Proper scoring rules for stochastic predictors.

A model trained with MSE on an uncertain target converges to the conditional mean. For a latent world model the
mean of several possible futures is a shrunken latent, and a VAE decoder renders shrunken latents as dim or black
frames (postmortem/postmortem.md, Task 5 root cause 10). The energy score is minimised by the true conditional
distribution instead (strictly proper for beta in (0, 2); Gneiting & Raftery, "Strictly Proper Scoring Rules,
Prediction, and Estimation", JASA 102(477), 2007). It needs at least two samples per input from a model with a
noise input; engression (Shen & Meinshausen, arXiv 2307.00835) trains neural generative regressors with it.
"""

from __future__ import annotations

import torch


def energy_score(samples: torch.Tensor, target: torch.Tensor, event_dims: int) -> torch.Tensor:
    """Unbiased estimate of the energy score (beta = 1), averaged over events; lower is better.

    samples: (m, *batch, *event), m >= 2 independent draws of the model given the same inputs.
    target: (*batch, *event). The last ``event_dims`` dimensions form one event (for example one latent frame),
    scored jointly with the Euclidean norm divided by sqrt(event size), so distances are on an RMS scale:
        (1/m) sum_i ||X_i - y|| - 1 / (m (m - 1)) sum_{i<j} ||X_i - X_j||.
    Gneiting & Raftery's convention has 1/2 E||X - X'||, which is the same quantity.
    """
    m = samples.shape[0]
    if m < 2:
        raise ValueError("the energy score needs at least two samples per input")
    dims = tuple(range(-event_dims, 0))

    def dist(d: torch.Tensor) -> torch.Tensor:  # RMS over the event; the epsilon keeps gradients finite at 0
        return (d.square().mean(dim=dims) + 1e-12).sqrt()

    fit = dist(samples - target.unsqueeze(0)).mean(dim=0)
    spread = sum(dist(samples[i] - samples[j]) for i in range(m) for j in range(i + 1, m)) / (m * (m - 1))
    return (fit - spread).mean()
