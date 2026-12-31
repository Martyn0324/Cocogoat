"""Run from the repo root: PYTHONPATH=. python postmortem/bench/vae_peak.py enc 16   (or: dec 16)

Peak extra memory of Task 5's VAE encoder / decoder under no_grad + bf16 autocast, per 256 px frame (CPU RSS)."""
import resource, sys, torch
from cocogoat.models.vae import VAE, VAEConfig
torch.set_num_threads(1)
which, n = sys.argv[1], int(sys.argv[2])
vae = VAE(VAEConfig(channels=(64, 128, 256, 256), blocks=(1, 2, 2, 2))).eval()
if which == "enc":
    x = torch.randn(n, 3, 256, 256)
else:
    x = torch.randn(n, vae.cfg.latent_channels, 32, 32)
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # GiB (ru_maxrss in KiB)
with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
    y = vae.encode_normalized(x) if which == "enc" else vae.decode_normalized(x)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
print(f"{which} n={n}: peak rise {peak - base:.2f} GiB = {(peak - base) / n * 1024:.0f} MiB per frame; out {tuple(y.shape)}")
