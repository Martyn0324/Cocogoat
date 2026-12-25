"""Perceptual loss (LPIPS-VGG). VGG is an ImageNet classifier - allowed by the project rules."""

from __future__ import annotations

import os

import torch
import torch.nn as nn


def build_lpips(random_backbone: bool = False, calibrated: bool = True) -> nn.Module:
    """LPIPS-VGG network.

    The lpips package ships its linear calibration weights in the legacy (non-zip) torch format, which
    ``torch.load`` refuses under its ``weights_only=True`` default on recent torch versions, so they are
    loaded here explicitly (the file is part of the installed package). ``random_backbone`` skips the VGG
    ImageNet download (offline CPU tests only); ``calibrated=False`` leaves the linear layers untrained.
    """
    import lpips

    net = lpips.LPIPS(net="vgg", pretrained=False, pnet_rand=random_backbone, verbose=False)
    if calibrated:
        path = os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", "vgg.pth")
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001 - legacy format: trusted file shipped inside the lpips package
            state = torch.load(path, map_location="cpu", weights_only=False)
        # the file holds only the linear layers (lin0..lin4; also reachable as lins.0..lins.4)
        _, unexpected = net.load_state_dict(state, strict=False)
        if unexpected or len(state) != len(net.lins):
            raise RuntimeError(f"unexpected LPIPS weight file contents: {sorted(state)}")
    return net


class PerceptualLoss(nn.Module):
    def __init__(self, device="cuda", random_weights: bool = False):
        super().__init__()
        # random_weights: random backbone and uncalibrated layers - offline CPU tests only
        net = build_lpips(random_backbone=random_weights, calibrated=not random_weights)
        self.net = net.to(device).eval().requires_grad_(False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Mean LPIPS between batches in [-1, 1] (differentiable w.r.t. both)."""
        return self.net(x.float(), y.float()).mean()
