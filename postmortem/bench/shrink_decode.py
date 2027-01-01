"""How a VAE decodes latents shrunk toward their mean (Task 5 root cause 10).

An MSE-trained world model predicts the conditional mean; under uncertainty that is the real latent shrunk toward
the mean latent by some alpha < 1. This decodes alpha x (normalised latent) of real images for alpha = 1 .. 0 and
prints the decoded frames' brightness and contrast (per-image std) relative to the unshrunk decode, and their L1
distance to it. A decoder whose output degrades in proportion to alpha washes frames out toward an average image;
one with a cliff turns a small shrinkage into a black frame.

Usage (repo root), one of:
  PYTHONPATH=. python postmortem/bench/shrink_decode.py --vae VAE.pt --images IMAGES.npy   (N, H, W, 3) uint8
  PYTHONPATH=. python postmortem/bench/shrink_decode.py --vae VAE.pt --mnist DIR           (coloured Moving MNIST)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cocogoat.models.vae import load_vae  # noqa: E402


def shrink_table(vae, x: torch.Tensor, alphas=(1.0, 0.9, 0.8, 0.6, 0.4, 0.2, 0.0)) -> list[dict]:
    rows = []
    with torch.no_grad():
        z = vae.encode_normalized(x)
        base = vae.decode_normalized(z).clamp(-1, 1)
        b0, c0 = ((base + 1) / 2).mean().item(), base.std(dim=(1, 2, 3)).mean().item()
        for a in alphas:
            d = vae.decode_normalized(a * z).clamp(-1, 1)
            rows.append({"alpha": a, "brightness": ((d + 1) / 2).mean().item() / b0,
                         "contrast": d.std(dim=(1, 2, 3)).mean().item() / c0,
                         "l1": (d - base).abs().mean().item()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", required=True)
    ap.add_argument("--images", default=None, help="(N, H, W, 3) uint8 .npy")
    ap.add_argument("--mnist", default=None, help="folder with torchvision's MNIST/ (coloured Moving MNIST clips)")
    ap.add_argument("--n", type=int, default=256)
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.images:
        arr = np.load(a.images, mmap_mode="r")
        idx = np.sort(np.random.default_rng(0).choice(len(arr), min(a.n, len(arr)), replace=False))
        u8 = np.ascontiguousarray(arr[idx])
    else:
        import t5_rehearsal as R
        low, seg, *_ = R.make_data(a.mnist, 8, 8, 24)
        u8 = low[np.flatnonzero(seg >= 8)[:a.n]]  # held-out clips' frames
    x = torch.from_numpy(u8).permute(0, 3, 1, 2).float() / 127.5 - 1
    vae = load_vae(Path(a.vae), torch.device("cpu")).eval()
    print(f"{a.vae}: {len(x)} images")
    for r in shrink_table(vae, x):
        print(f"  alpha {r['alpha']:.1f}: brightness x{r['brightness']:.3f}  contrast x{r['contrast']:.3f}  "
              f"L1 to the unshrunk decode {r['l1']:.3f}")


if __name__ == "__main__":
    main()
