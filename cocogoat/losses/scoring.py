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
import torch.nn.functional as F


def energy_score(samples: torch.Tensor, target: torch.Tensor, event_dims: int, alpha: float = 1.0) -> torch.Tensor:
    """Unbiased estimate of the energy score (beta = 1), averaged over events; lower is better.

    samples: (m, *batch, *event), m >= 2 independent draws of the model given the same inputs.
    target: (*batch, *event). The last ``event_dims`` (>= 1) dimensions form one event (for example one latent
    frame), scored jointly with the Euclidean norm divided by sqrt(event size), so distances are on an RMS scale:
        (1/m) sum_i ||X_i - y|| - (1 - eps) / (m (m - 1)) sum_{i<j} ||X_i - X_j||,   eps = (1 - alpha) / m.
    Gneiting & Raftery's convention has 1/2 E||X - X'||, which is the same quantity. alpha = 1 is the fair
    (unbiased) form. alpha < 1 is the "almost fair" form of Lang et al. (AIFS-CRPS, arXiv 2412.15832; they train
    with alpha = 0.95): alpha x fair + (1 - alpha) x the standard ensemble estimator. It removes the fair form's
    degeneracy (with all samples but one equal to the target, the remaining one is unconstrained), which reduced
    precision makes more likely, at the price of a slight bias toward too little spread.

    In high dimensions the whole-event norm concentrates, and the score then depends on little more than the
    per-dimension means and variances: on a blob-at-a-random-position toy, "mean + independent noise of the right
    variance" scores like the true distribution from 256 dimensions up (postmortem/evidence.md, "Energy score:
    what it sees as the event grows"). Small events (per element, or multiscale_crps) keep more of the structure.
    """
    m = samples.shape[0]
    if m < 2:
        raise ValueError("the energy score needs at least two samples per input")
    if event_dims < 1:
        raise ValueError("event_dims must be >= 1 (for per-element scores add a trailing dimension of size 1)")
    dims = tuple(range(-event_dims, 0))

    def dist(d: torch.Tensor) -> torch.Tensor:  # RMS over the event; the epsilon keeps gradients finite at 0
        return (d.square().mean(dim=dims) + 1e-12).sqrt()

    fit = dist(samples - target.unsqueeze(0)).mean(dim=0)
    spread = sum(dist(samples[i] - samples[j]) for i in range(m) for j in range(i + 1, m)) / (m * (m - 1))
    return (fit - (1 - (1 - alpha) / m) * spread).mean()


def multiscale_crps(samples: torch.Tensor, target: torch.Tensor, scales=(1, 2, 4, 8),
                    alpha: float = 1.0) -> torch.Tensor:
    """Per-element CRPS of frames average-pooled over their last two (spatial) dimensions, averaged over scales.

    samples: (m, *batch, C, H, W); target: (*batch, C, H, W); H and W divisible by every scale. Each pooled value is
    scored on its own (the energy score of a scalar is the CRPS), so no norm concentrates with the frame size and
    the cost is linear in it. Scale 1 sees only per-element distributions; pooling at scale k turns dependence
    between neighbours within k x k cells into the distribution of their mean, which scale 1 cannot see. Related:
    a multi-scale loss for AIFS-CRPS (Lang, Leutbecher & Maciel, arXiv 2506.10868; only its abstract was read,
    so its construction may differ from this one).
    """
    m = samples.shape[0]
    c, h, w = target.shape[-3:]
    if any(h % k or w % k for k in scales):
        raise ValueError(f"frame size {h}x{w} is not divisible by every scale in {scales}")
    x, y = samples.reshape(-1, c, h, w), target.reshape(-1, c, h, w)
    total = 0.0
    for k in scales:
        xp, yp = (F.avg_pool2d(x, k), F.avg_pool2d(y, k)) if k > 1 else (x, y)
        total = total + energy_score(xp.reshape(m, -1, 1), yp.reshape(-1, 1), event_dims=1, alpha=alpha)
    return total / len(scales)


def haar_crps(samples: torch.Tensor, target: torch.Tensor, scales=(1, 2, 4, 8), alpha: float = 1.0) -> torch.Tensor:
    """Per-element CRPS of 2-D Haar coefficients, averaged over terms: at each scale k the k x k cell averages (as
    multiscale_crps) and, for k > 1, the three differences between the half-size sub-cells of each cell (left half
    minus right half, top minus bottom, main diagonal minus anti-diagonal, each a difference of sub-cell means).

    samples: (m, *batch, C, H, W); target: (*batch, C, H, W); H and W divisible by every scale. Why these
    directions: the energy score equals sqrt(pi) Gamma((d+1)/2) / Gamma(d/2) times the mean CRPS of 1-D
    projections onto uniformly random directions (the energy distance as an average of projected 1-D distances,
    Baringhaus & Franz 2004), and in high dimension almost every such projection is nearly Gaussian (Diaconis &
    Freedman, Ann. Statist. 12(3), 1984), so the whole-frame score sees little beyond means and covariances
    (postmortem/evidence.md, "Why the whole-vector score misses structure"). Local averages and local differences
    are directions along which images are far from Gaussian; the differences see edges and orientation, which cell
    averages cannot. Cost linear in the frame size, like multiscale_crps.
    """
    m = samples.shape[0]
    c, h, w = target.shape[-3:]
    if any(h % k or w % k for k in scales):
        raise ValueError(f"frame size {h}x{w} is not divisible by every scale in {scales}")
    x, y = samples.reshape(-1, c, h, w), target.reshape(-1, c, h, w)

    def crps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return energy_score(a.reshape(m, -1, 1), b.reshape(-1, 1), event_dims=1, alpha=alpha)

    def details(v: torch.Tensor):  # v: sub-cell means; each 2 x 2 block of v is one cell's four sub-cells
        tl, tr, bl, br = v[..., 0::2, 0::2], v[..., 0::2, 1::2], v[..., 1::2, 0::2], v[..., 1::2, 1::2]
        return (tl + bl - tr - br) / 2, (tl + tr - bl - br) / 2, (tl + br - tr - bl) / 2

    terms = []
    for k in scales:
        terms.append(crps(*((F.avg_pool2d(x, k), F.avg_pool2d(y, k)) if k > 1 else (x, y))))
        if k > 1:
            xs, ys = (F.avg_pool2d(x, k // 2), F.avg_pool2d(y, k // 2)) if k > 2 else (x, y)
            terms += [crps(a, b) for a, b in zip(details(xs), details(ys))]
    return sum(terms) / len(terms)
