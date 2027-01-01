"""Train a small generator on "one blob at a random position" (D = 64) with each loss and each noise design.

Usage: python postmortem/bench/score_training_toy.py es,crps,ms,haar[,mse] [seed]   (CPU, ~1 min per arm)
noise: 'dim' = one noise value per output position (like the world model's per-token noise);
       'glob' = one shared 8-dim vector per sample (like FGN's global noise, arXiv 2506.10772).
loss:  'es' = energy score of the whole vector; 'crps' = per-element fair CRPS; 'ms' = per-element CRPS of the
       signal average-pooled at scales 1..64 (cocogoat.losses.multiscale_crps does the same on 2-D frames);
       'haar' = the same plus the CRPS of half-cell differences (Haar wavelet details) at each scale;
       'mse' = reference (run with 'glob' noise only).
Structure metric: cosine similarity of each sample with its best-matching single blob (true samples: 0.978), and
how many of the 64 positions the samples' peaks reach. Results: postmortem/evidence.md.
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from cocogoat.losses import energy_score

torch.manual_seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
torch.set_num_threads(1)
D, W = 64, 2.0
grid = torch.arange(D).float()
blobs = torch.exp(-0.5 * ((grid[None] - grid[:, None]) / W) ** 2)  # (D positions, D)
tmpl = blobs / blobs.norm(dim=1, keepdim=True)


def data(n):
    return blobs[torch.randint(D, (n,))] + 0.05 * torch.randn(n, D)


def structure(x):  # best cosine with a single blob; and the number of positions hit by the samples' argmax
    cos = (x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)) @ tmpl.T
    return cos.max(1).values.mean().item(), len(set(x.argmax(1).tolist()))


def run(noise, loss, steps=3000, bs=256):
    nz = D if noise == "dim" else 8
    g = nn.Sequential(nn.Linear(nz, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, D))
    opt = torch.optim.Adam(g.parameters(), 1e-3)
    for _ in range(steps):
        y = data(bs)
        x = g(torch.randn(2, bs, nz))
        if loss == "es":
            L = energy_score(x, y, event_dims=1)
        elif loss == "crps":
            L = energy_score(x.unsqueeze(-1), y.unsqueeze(-1), event_dims=1)
        elif loss == "haar":  # CRPS of Haar coefficients: cell averages (as "ms") plus half-cell differences
            L, n_terms = 0, 0
            for k in (1, 2, 4, 8, 16, 32, 64):
                xa = F.avg_pool1d(x.reshape(-1, 1, D), k).reshape(2, bs, -1)
                ya = F.avg_pool1d(y.reshape(-1, 1, D), k).reshape(bs, -1)
                L = L + energy_score(xa.unsqueeze(-1), ya.unsqueeze(-1), event_dims=1)
                n_terms += 1
                if k > 1:  # detail: left half-cell average minus right half-cell average
                    xh = F.avg_pool1d(x.reshape(-1, 1, D), k // 2).reshape(2, bs, -1)
                    yh = F.avg_pool1d(y.reshape(-1, 1, D), k // 2).reshape(bs, -1)
                    xd, yd = xh[..., 0::2] - xh[..., 1::2], yh[..., 0::2] - yh[..., 1::2]
                    L = L + energy_score(xd.unsqueeze(-1), yd.unsqueeze(-1), event_dims=1)
                    n_terms += 1
            L = L / n_terms
        elif loss == "ms":  # multi-scale: per-element CRPS of average-pooled signals, scales 1..64
            L = sum(energy_score(F.avg_pool1d(x.reshape(-1, 1, D), k).reshape(2, bs, -1).unsqueeze(-1),
                                 F.avg_pool1d(y.reshape(-1, 1, D), k).reshape(bs, -1).unsqueeze(-1), event_dims=1)
                    for k in (1, 2, 4, 8, 16, 32, 64)) / 7
        else:
            L = (x[0] - y).square().mean()
        opt.zero_grad()
        L.backward()
        opt.step()
    with torch.no_grad():
        y = data(4000)
        x = g(torch.randn(2, 4000, nz))
        es = energy_score(x, y, event_dims=1).item()
        crps = energy_score(x.unsqueeze(-1), y.unsqueeze(-1), event_dims=1).item()
        cos, hit = structure(x[0])
    return es, crps, cos, hit


ty = data(4000)
print(f"reference: true samples cosine {structure(ty)[0]:.3f}, positions hit {structure(ty)[1]} of {D}")
for noise in ("dim", "glob"):
    for loss in sys.argv[1].split(","):
        if loss == "mse" and noise == "dim":
            continue
        es, crps, cos, hit = run(noise, loss)
        print(f"noise {noise:4s} loss {loss:4s}: ES {es:.4f}  CRPS {crps:.4f}  blob cosine {cos:.3f}  "
              f"positions hit {hit}")
        sys.stdout.flush()
