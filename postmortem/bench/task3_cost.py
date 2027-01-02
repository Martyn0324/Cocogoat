"""Forward FLOPs per sample of Task 3's GAN-stage parts (real configs, fp32), composed into one training step.

Each step decodes real latents twice (no gradient), generates and decodes fakes twice (once with gradients through
the decoder), and runs both critics on reals and fakes. The composition counts a backward pass as 2x its forward, an
input-gradient-only pass as 1x, and R1/R2 (every reg_every steps) as ~2x per input: an estimate, unlike the
per-part forward counts (vae_cost.py's counter). The second table is the decoder fine-tuning recipe (img_real
"pixels", dec_ft; postmortem Task 3 root cause 2 (g)), composed the same way.

    PYTHONPATH=. python postmortem/bench/task3_cost.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
from vae_cost import FlopCount  # noqa: E402

from cocogoat.models.gan2d import Discriminator  # noqa: E402
from cocogoat.models.latent_gan import LatentGenerator  # noqa: E402
from cocogoat.losses.perceptual import PerceptualLoss  # noqa: E402
from cocogoat.models.vae import VAE  # noqa: E402
from cocogoat.tasks.task3_latent_gan import Task3Config  # noqa: E402

torch.set_num_threads(1)
cfg = Task3Config()
vae = VAE(cfg.vae_stage.vae).eval()
lc, ls = vae.cfg.latent_channels, cfg.resolution // vae.cfg.downsample
cfg.G.latent_channels, cfg.G.latent_size, cfg.G.num_classes = lc, ls, 100
cfg.D_img.resolution, cfg.D_img.num_classes = cfg.resolution, 100
cfg.D_lat.resolution, cfg.D_lat.in_channels, cfg.D_lat.num_classes = ls, lc, 100
G, D_img, D_lat = LatentGenerator(cfg.G), Discriminator(cfg.D_img), Discriminator(cfg.D_lat)
B = 2
z = torch.randn(B, lc, ls, ls); zg = torch.randn(B, cfg.G.z_global_dim); c = torch.randint(0, 100, (B,))
x = torch.randn(B, 3, cfg.resolution, cfg.resolution)
f = {}
with torch.no_grad():
    for name, fn in (("G", lambda: G(z, zg, c)), ("decoder", lambda: vae.decode_normalized(z)),
                     ("D_img", lambda: D_img(x, c)), ("D_lat", lambda: D_lat(z, c))):
        with FlopCount() as fc:
            fn()
        f[name] = fc.total / B
print({k: f"{v / 1e9:.3f} GFLOP" for k, v in f.items()})
# one training step (train_step): fwd = 1, bwd = 2 (input + weight grads), input-grad only ~1
reg = 1 / cfg.reg_every  # R1/R2 every 8 steps: double backward through the critic, ~2 extra fwd-equivalents per input
d_step = {"decoder": 2 * f["decoder"], "G": f["G"],                                   # no-grad decodes, G fwd
          "D_img": 2 * 3 * f["D_img"] + reg * 2 * 2 * 3 * f["D_img"],              # reals + fakes, fwd+bwd (+R1/R2)
          "D_lat": 2 * 3 * f["D_lat"] + reg * 2 * 2 * 3 * f["D_lat"]}
g_step = {"decoder": f["decoder"] + 2 * f["decoder"], "G": 3 * f["G"],  # real decode; fake fwd + input grad (VAE frozen)
          "D_img": f["D_img"] + 2 * f["D_img"], "D_lat": f["D_lat"] + 2 * f["D_lat"]}  # real fwd; fake fwd + input grad
tot = {k: d_step[k] + g_step[k] for k in d_step}
T = sum(tot.values())
print(f"per sample and step ~{T / 1e9:.1f} GFLOP (estimate: fwd 1x, bwd 2x, input-grad 1x, R1/R2 ~2x per input every {cfg.reg_every})")
for k, v in tot.items():
    print(f"  {k:8s} {v / 1e9:6.1f} GFLOP {100 * v / T:5.1f}%")
print(f"  of which the two no-grad decodes of real latents: {2 * f['decoder'] / 1e9:.1f} GFLOP {100 * 2 * f['decoder'] / T:.1f}%")

# The recipe: real pixels replace both decodes of real latents; the fakes' decode also gets weight gradients (fwd +
# full bwd); the anchor decodes one batch of posterior samples (fwd + bwd) through LPIPS (fwd on both images, then
# twice the input gradient through the reconstruction's branch: the last-layer norm, then the backward pass).
lp = PerceptualLoss("cpu", random_weights=True)  # same architecture and FLOPs as the calibrated network
with torch.no_grad(), FlopCount() as fc:
    lp(x, x)
f["lpips"] = fc.total / B
ft = {**tot, "decoder": f["decoder"] + 3 * f["decoder"] + 3 * f["decoder"],  # critic-step fakes; fakes fwd+bwd; anchor
      "LPIPS": f["lpips"] + 2 * f["lpips"] / 2}
T_ft = sum(ft.values())
print(f"decoder fine-tuning recipe: per sample and step ~{T_ft / 1e9:.1f} GFLOP ({T_ft / T:.2f}x the frozen decoder's; "
      f"LPIPS fwd {f['lpips'] / 1e9:.2f} GFLOP on both images)")
for k, v in ft.items():
    print(f"  {k:8s} {v / 1e9:6.1f} GFLOP {100 * v / T_ft:5.1f}%")
