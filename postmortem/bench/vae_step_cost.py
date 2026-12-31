"""Interleaved timing (1 thread): one VAE training step's VAE part (forward, L1 + LPIPS + KL, backward) on the
f8 bench config with 32 px crops, batch 16, with and without GRN, and decoder-only (encoder without grad)."""
import sys, time, statistics
import torch
sys.path.insert(0, "/home/user/Cocogoat")
from cocogoat.models.vae import VAE, VAEConfig, kl_divergence
from cocogoat.losses.perceptual import PerceptualLoss
torch.set_num_threads(1); torch.manual_seed(0)
base = dict(latent_channels=16, channels=(32, 64, 128, 128), blocks=(1, 1, 1, 1), mid_blocks=1, attn=True, heads=4,
            expansion=2.0, kernel=7, up="resize")
lp = PerceptualLoss("cpu"); x = torch.rand(16, 3, 32, 32) * 2 - 1
models = {"plain": VAE(VAEConfig(**base)), "grn": VAE(VAEConfig(**base, grn=True))}
def step(vae, dec_only):
    if dec_only:
        with torch.no_grad():
            m, lv = vae.encode(x); z = vae.reparameterize(m, lv)
        rec = vae.decode(z)
    else:
        rec, m, lv, z = vae(x)
    loss = (x - rec).abs().mean() + lp(rec, x) + 1e-3 * kl_divergence(m, lv)
    vae.zero_grad(set_to_none=True); loss.backward()
arms = [("plain", False), ("grn", False), ("plain", True)]
times = {a: [] for a in arms}
for a in arms:
    step(models[a[0]], a[1])  # warm-up
for _ in range(6):
    for a in arms:
        t = time.perf_counter()
        for _ in range(3):
            step(models[a[0]], a[1])
        times[a].append((time.perf_counter() - t) / 3)
med = {a: statistics.median(v) for a, v in times.items()}
for a, v in med.items():
    print(f"{a[0]:5s} dec_only={a[1]!s:5s} {v * 1000:7.1f} ms/step  ({v / med[('plain', False)]:.3f}x plain)")
