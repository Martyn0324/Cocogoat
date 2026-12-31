"""(postmortem bench; paths are the session scratchpad) How much does the KL term matter in the trained f8 bench VAE (V8_crop, step 7000, kl 1e-3)?
(1) Decode posterior means vs posterior samples on held-out images: the gap bounds what less posterior noise
    (a lower KL weight) could gain in reconstruction.  (2) Share of the training gradient from beta*KL vs L1+LPIPS."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/home/user/Cocogoat")
from cocogoat.models.vae import VAE, VAEConfig, kl_divergence
from cocogoat.losses.perceptual import PerceptualLoss
from cocogoat.data.augment import random_crops
torch.set_num_threads(1); torch.manual_seed(0)
S = "/tmp/claude-0/s/896917236125/scratchpad"
a = json.load(open(f"{S}/t3/V8_crop/args.json"))
cfg = VAEConfig(latent_channels=a["latent"], channels=tuple(int(c) for c in a["channels"].split(",")),
                blocks=tuple(int(b) for b in a["blocks"].split(",")), mid_blocks=1, attn=bool(a["attn"]), heads=4,
                expansion=a["expansion"], kernel=a["kernel"], up=a["up"])
vae = VAE(cfg); vae.load_state_dict(torch.load(f"{S}/t3/V8_crop_s7000/resume.pt", weights_only=False)["vae"]); vae.eval()
data = np.load(a["data"], mmap_mode="r"); n_test = a["n_test"]
to_f = lambda u: torch.from_numpy(np.ascontiguousarray(u)).permute(0, 3, 1, 2).float() / 127.5 - 1
x = to_f(data[-n_test:][:500]); lp = PerceptualLoss("cpu")
psnr = lambda u, v: (10 * torch.log10(4.0 / (u - v).square().mean(dim=(1, 2, 3)))).mean().item()
with torch.no_grad():
    m, lv = vae.encode(x); s = (0.5 * lv).exp()
    xm = vae.decode(m).clamp(-1, 1); xs = vae.decode(m + torch.randn_like(m) * s).clamp(-1, 1)
    spread = m.std(dim=(0, 2, 3))  # per-channel spread of the means over images and positions
    rel = (s.mean(dim=(0, 2, 3)) / spread)
    print(f"posterior std / latent spread: mean {rel.mean():.4f} (min {rel.min():.4f}, max {rel.max():.4f})")
    print(f"PSNR(dec(mean), x) {psnr(xm, x):.3f} dB   PSNR(dec(sample), x) {psnr(xs, x):.3f} dB   "
          f"PSNR(dec(mean), dec(sample)) {psnr(xm, xs):.2f} dB")
    print(f"LPIPS(dec(mean), x) {lp(xm, x).item():.4f}   LPIPS(dec(sample), x) {lp(xs, x).item():.4f}")
    print(f"KL per latent element {kl_divergence(m, lv).item():.3f} nats")
# gradient shares on a training-like batch (32 px crops, posterior sample), at the full KL weight
vae.train(); beta = a["kl"]; enc = list(vae.encoder.parameters()); allp = list(vae.parameters())
idx = torch.randint(0, len(data) - n_test, (32,)); xb = random_crops(to_f(data[np.sort(idx.numpy())]), a["crop"])
rec, mean, logvar, z = vae(xb)
nll = (xb - rec).abs().mean() + a["lpips"] * lp(rec, xb); klt = beta * kl_divergence(mean, logvar)
for name, ps in (("encoder", enc), ("all", allp)):
    g1 = torch.autograd.grad(nll, ps, retain_graph=True, allow_unused=True)
    g2 = torch.autograd.grad(klt, ps, retain_graph=True, allow_unused=True)
    f = lambda gs: torch.cat([g.flatten() for g in gs if g is not None])
    a1, a2 = f(g1), f([g if g is not None else torch.zeros_like(p) for g, p in zip(g2, ps)][:len(g1)])
    print(f"{name}: |grad beta*KL| / |grad L1+LPIPS| = {a2.norm() / a1.norm():.4f}; cosine {torch.nn.functional.cosine_similarity(a1, a2, dim=0):+.3f}")
