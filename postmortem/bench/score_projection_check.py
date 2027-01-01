"""Why the whole-vector energy score loses structure in high dimensions (CPU, seconds).

1. Identity: ES = C_d x the mean CRPS of 1-D projections onto uniformly random unit directions,
   C_d = sqrt(pi) Gamma((d+1)/2) / Gamma(d/2) (the energy distance as an average of projected 1-D distances;
   Baringhaus & Franz 2004, cited by arXiv 1911.02753). Checked here with 4096 random directions.
2. Most 1-D projections of high-dimensional data are nearly Gaussian (Diaconis & Freedman, Ann. Statist. 12(3),
   1984), so a distribution and a Gaussian with the same mean and covariance score alike along random
   directions; along local directions (averages over 8 neighbouring values) they do not.
Data: one blob (width 2) at a random position in D = 256 values, plus noise of sd 0.05. Results: evidence.md.
"""
import math

import torch

torch.manual_seed(0)
n, D = 4000, 256
grid = torch.arange(D).float()
blobs = torch.exp(-0.5 * ((grid[None] - grid[:, None]) / 2.0) ** 2)


def draw(m):
    return blobs[torch.randint(D, (m,))] + 0.05 * torch.randn(m, D)


y, X = draw(n), torch.stack([draw(n), draw(n)])
pool = draw(100000)
mu, L = pool.mean(0), torch.linalg.cholesky(torch.cov(pool.T) + 1e-6 * torch.eye(D))
G = mu + torch.randn(2, n, D) @ L.T  # Gaussian twin: the blobs' mean and covariance


def es_l2(x, t):  # Euclidean energy score, fair form, m = 2
    return ((x - t).norm(dim=-1).mean(0) - 0.5 * (x[0] - x[1]).norm(dim=-1)).mean()


def crps_dir(x, t, u):  # mean CRPS of the projections onto the rows of u
    xp, tp = x @ u.T, t @ u.T
    return ((xp - tp).abs().mean(0) - 0.5 * (xp[0] - xp[1]).abs()).mean()


def kurt(v):  # median excess kurtosis over columns
    v = v - v.mean(0)
    return ((v ** 4).mean(0) / (v ** 2).mean(0) ** 2 - 3).median().item()


Cd = math.sqrt(math.pi) * math.exp(math.lgamma((D + 1) / 2) - math.lgamma(D / 2))
U = torch.randn(4096, D)
U = U / U.norm(dim=1, keepdim=True)
cells = torch.zeros(D // 8, D)
for i in range(D // 8):
    cells[i, 8 * i:8 * i + 8] = 1 / math.sqrt(8)
print(f"truth: energy score {es_l2(X, y):.4f}, C_d x random-projection CRPS {Cd * crps_dir(X, y, U):.4f}")
print(f"Gaussian twin: energy score {es_l2(G, y):.4f}, C_d x random-projection CRPS {Cd * crps_dir(G, y, U):.4f}")
print(f"twin / truth: random directions {(crps_dir(G, y, U) / crps_dir(X, y, U)).item():.4f}, "
      f"8-value averages {(crps_dir(G, y, cells) / crps_dir(X, y, cells)).item():.4f}")
print(f"median excess kurtosis of the projected truth: random directions {kurt(X[0] @ U[:256].T):.3f}, "
      f"8-value averages {kurt(X[0] @ cells.T):.3f}")
