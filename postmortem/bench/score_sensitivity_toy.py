"""How much does a score prefer structured predictions over unstructured ones, as the event size D grows?

Target: one Gaussian blob (width 2) at a uniformly random position in a length-D signal, plus noise of sd 0.05.
Candidate predictive distributions (the position is unknown to the model, so the truth is "a blob somewhere"):
  A true: a blob at an independent random position (the true predictive distribution)
  B mean: the average over positions (what MSE training converges to)
  C mean+iid: the average plus independent noise with the true per-dimension variance (no structure)
  D mean+cov: the average plus Gaussian noise with the true covariance (right first and second moments)
Scores: the energy score of the whole signal (cocogoat.losses.energy_score, m = 2 samples), then the per-element
CRPS (each value scored on its own, as the weather models train). The percentages are each candidate's gap to A.
Last part: a 2-D frame (4 channels, 8x8, one blob at a random cell) and a candidate whose values are drawn
independently from their exact marginals, scored per element, multi-scale (multiscale_crps) and whole-frame.
Results and reading: postmortem/evidence.md ("Energy score: what it sees as the event grows"). CPU, ~1 min.
"""
import torch
import torch.nn.functional as F

from cocogoat.losses import energy_score

torch.manual_seed(0)
n = 4000
for D in (16, 64, 256, 1024):
    grid = torch.arange(D).float()
    blobs = torch.exp(-0.5 * ((grid[None] - grid[:, None]) / 2.0) ** 2)  # blob at every position (D, D)

    def draw(k):  # k: (n,) positions
        return blobs[k] + 0.05 * torch.randn(len(k), D)

    y = draw(torch.randint(D, (n,)))
    pool = draw(torch.randint(D, (200000,)))
    mu, cov = pool.mean(0), torch.cov(pool.T) + 1e-6 * torch.eye(D)
    L = torch.linalg.cholesky(cov)
    models = {"A true": torch.stack([draw(torch.randint(D, (n,))) for _ in range(2)]),
              "B mean": mu.expand(2, n, D).clone(),
              "C mean+iid": mu + pool.std(0) * torch.randn(2, n, D),
              "D mean+cov": mu + torch.randn(2, n, D) @ L.T}
    es = {k: energy_score(x, y, event_dims=1).item() for k, x in models.items()}
    mse = {k: (x[0] - y).square().mean().item() for k, x in models.items()}
    a = es["A true"]
    print(f"D={D:5d}  ES: " + "  ".join(f"{k} {v:.4f} ({100 * (v / a - 1):+.1f}%)" for k, v in es.items()))
    print("         MSE: " + "  ".join(f"{k} {v:.4f}" for k, v in mse.items()))

print("per-element (marginal) fair CRPS, the weather models' loss: each value scored on its own")
torch.manual_seed(0)
for D in (16, 256, 1024):
    grid = torch.arange(D).float()
    blobs = torch.exp(-0.5 * ((grid[None] - grid[:, None]) / 2.0) ** 2)

    def draw(k):
        return blobs[k] + 0.05 * torch.randn(len(k), D)

    y = draw(torch.randint(D, (n,)))
    pool = draw(torch.randint(D, (200000,)))
    mu, cov = pool.mean(0), torch.cov(pool.T) + 1e-6 * torch.eye(D)
    L = torch.linalg.cholesky(cov)
    models = {"A true": torch.stack([draw(torch.randint(D, (n,))) for _ in range(2)]),
              "B mean": mu.expand(2, n, D).clone(),
              "C mean+iid": mu + pool.std(0) * torch.randn(2, n, D),
              "D mean+cov": mu + torch.randn(2, n, D) @ L.T}
    crps = {k: energy_score(x.unsqueeze(-1), y.unsqueeze(-1), event_dims=1).item() for k, x in models.items()}
    a = crps["A true"]
    print(f"D={D:5d}  CRPS: " + "  ".join(f"{k} {v:.4f} ({100 * (v / a - 1):+.1f}%)" for k, v in crps.items()))

print("2-D frame (4 x 8 x 8): per element, multi-scale (pool 1, 2, 4, 8) and whole-frame scores")
torch.manual_seed(0)
n, C, S = 4000, 4, 8
yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing="ij")
cen = torch.stack([yy.flatten(), xx.flatten()], 1)  # 64 positions
blobs = torch.exp(-((yy[None] - cen[:, 0, None, None]) ** 2 + (xx[None] - cen[:, 1, None, None]) ** 2) / 2.0)
chan = torch.randn(C)  # fixed channel pattern


def draw2(k):
    return chan[None, :, None, None] * blobs[k][:, None] + 0.05 * torch.randn(len(k), C, S, S)


y = draw2(torch.randint(64, (n,)))
pool = draw2(torch.randint(64, (100000,)))
mu, sd = pool.mean(0), pool.std(0)
A = torch.stack([draw2(torch.randint(64, (n,))) for _ in range(2)])
Cm = mu + sd * torch.randn(2, n, C, S, S)
flat = pool.reshape(len(pool), -1)
pick = torch.randint(len(pool), (2, n, flat.shape[1]))
indep = flat[pick, torch.arange(flat.shape[1])[None, None]].reshape(2, n, C, S, S)


for name, x in (("mean+iid Gaussian", Cm), ("independent exact marginals", indep)):
    row = []
    for scales in ((1,), (1, 2, 4, 8)):
        vals = []
        for cand in (A, x):
            tot = 0
            for k in scales:
                xp = F.avg_pool2d(cand.reshape(-1, C, S, S), k) if k > 1 else cand.reshape(-1, C, S, S)
                yp = F.avg_pool2d(y, k) if k > 1 else y
                tot = tot + energy_score(xp.reshape(2, -1, 1), yp.reshape(-1, 1), event_dims=1)
            vals.append((tot / len(scales)).item())
        row.append(f"{'per element' if len(scales) == 1 else 'multi-scale'} {100 * (vals[1] / vals[0] - 1):+.1f}%")
    es_a, es_x = energy_score(A, y, 3).item(), energy_score(x, y, 3).item()
    print(f"{name}: " + "  ".join(row) + f"  whole-frame {100 * (es_x / es_a - 1):+.1f}%")
