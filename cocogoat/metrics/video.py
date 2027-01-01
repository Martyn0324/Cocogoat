"""Frame-level reconstruction / prediction metrics (inputs NCHW in [-1, 1])."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-image PSNR in dB for images in [-1, 1] (computed on the [0, 1] scale)."""
    mse = ((x.float() - y.float()) / 2).square().flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


def ink_mask(x: torch.Tensor, threshold: float = 0.25) -> torch.Tensor:
    """(N, 1, H, W) bool stroke mask of images in [-1, 1]: the brightest channel above ``threshold`` on the [0, 1]
    scale (for digits drawn in colours with one channel at full intensity, as in colored_moving_mnist)."""
    return ((x.float().clamp(-1, 1) + 1) / 2).amax(1, keepdim=True) > threshold


def stroke_f1(pred: torch.Tensor, real: torch.Tensor, tol: int = 1) -> tuple[float, float]:
    """Overlap of two stroke masks (ink_mask), pooled over the batch, with ``tol`` px of tolerance: precision is the
    share of predicted ink within ``tol`` px of real ink, recall the share of real ink within ``tol`` px of
    predicted ink. Returns (F1, predicted / real ink pixels); F1 is 0 when nothing is predicted (a faded frame).
    The tolerance forgives a blur or a miss of up to ``tol`` px; the ink ratio shows the blur's extra ink."""
    k = 2 * tol + 1
    near_p = F.max_pool2d(pred.float(), k, 1, tol) > 0
    near_r = F.max_pool2d(real.float(), k, 1, tol) > 0
    n_p, n_r = pred.sum().item(), real.sum().item()
    prec = (pred & near_r).sum().item() / max(n_p, 1)
    rec = (real & near_p).sum().item() / max(n_r, 1)
    return (2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0), n_p / max(n_r, 1)


def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-coords.square() / (2 * sigma * sigma))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]


def ssim(x: torch.Tensor, y: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-image SSIM (Wang et al. 2004) on the [0, 1] scale, averaged over channels."""
    x = (x.float() + 1) / 2
    y = (y.float() + 1) / 2
    c = x.shape[1]
    w = _gaussian_window(window, sigma, x.device).expand(c, 1, window, window)
    pad = window // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=c)
    mu_y = F.conv2d(y, w, padding=pad, groups=c)
    sxx = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x.square()
    syy = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y.square()
    sxy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x.square() + mu_y.square() + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1)


class LPIPSMetric(torch.nn.Module):
    """LPIPS (VGG) distance; ``random_weights=True`` only for offline CPU tests."""

    def __init__(self, device="cuda", random_weights: bool = False):
        super().__init__()
        from cocogoat.losses.perceptual import build_lpips

        self.net = build_lpips(random_backbone=random_weights, calibrated=not random_weights)
        self.net = self.net.to(device).eval().requires_grad_(False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.net(x.float(), y.float()).flatten()
