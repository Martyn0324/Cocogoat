"""Gradient of each Task 5 generator loss term on the world model and the image generator (CPU diagnostic).

Loads a checkpoint of the rehearsal's world-GAN stage (bench/t5_rehearsal.py), builds batches as the stage's
make_batch does, and prints for each term (rollout MSE, context MSE, OT, and each critic's generator loss alone)
the norm of its gradient on G_wm's and G_img's parameters, plus the cosine of each critic's gradient on G_wm
with the MSE terms' gradient. Used for Task 5 root cause 10 (postmortem.md).

Usage (repo root): PYTHONPATH=. python postmortem/bench/t5_grad_terms.py --run DIR --mnist DIR [--batches 3]
(--run: the rehearsal's --out; reads worldgan/ckpt/latest.pt and vae/vae.pt unless --ckpt / --vae are given)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_rehearsal as R  # noqa: E402
import cocogoat.tasks.task5_world_gan as t5  # noqa: E402
from cocogoat.data.video import LatentClipBank  # noqa: E402
from cocogoat.models.gan2d import Discriminator  # noqa: E402
from cocogoat.models.latent_gan import LatentGenerator  # noqa: E402
from cocogoat.models.vae import load_vae  # noqa: E402
from cocogoat.models.world import WorldModel  # noqa: E402
from cocogoat.tasks.task4_hires import perturb  # noqa: E402
from cocogoat.train.adversarial import AdversarialTrainer, CriticSlot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mnist", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--vae", default=None)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--train_clips", type=int, default=360)
    ap.add_argument("--hold", type=int, default=40)
    ap.add_argument("--frames", type=int, default=24)
    a = ap.parse_args()
    run = Path(a.run)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    args = argparse.Namespace(out=str(run), frames=a.frames, hold=a.hold, gan_hours=2.5, batch=16, vae_hours=0.5)
    cfg = R.rehearsal_config(args)
    low, seg, _, _, emb, _ = R.make_data(a.mnist, a.train_clips, a.hold, a.frames)
    dev = torch.device("cpu")
    vae = load_vae(a.vae or run / "vae" / "vae.pt", dev).requires_grad_(False).eval()
    lc, ls = vae.cfg.latent_channels, cfg.low_res // vae.cfg.downsample
    train = seg < a.train_clips
    bank = LatentClipBank(t5._Rows(low, np.flatnonzero(train)), seg[train], vae.encode_normalized, dev)
    T = cfg.ctx + cfg.roll
    cfg.G_img.latent_channels, cfg.G_img.latent_size = lc, ls
    cfg.wm.latent_channels, cfg.wm.latent_size, cfg.wm.max_frames = lc, ls, T - 1
    cfg.D_lat.resolution, cfg.D_lat.in_channels = ls, lc
    cfg.D_T.resolution, cfg.D_T.in_channels = ls, lc * cfg.window
    G_img, G_wm = LatentGenerator(cfg.G_img), WorldModel(cfg.wm)
    D_lat, D_img, D_T = Discriminator(cfg.D_lat), Discriminator(cfg.D_img), Discriminator(cfg.D_T)
    st = torch.load(a.ckpt or run / "worldgan" / "ckpt" / "latest.pt", map_location="cpu", weights_only=False)
    for k, m in (("G_img", G_img), ("G_wm", G_wm), ("D_lat", D_lat), ("D_img", D_img), ("D_T", D_T)):
        m.load_state_dict(st[k])
    print("checkpoint step", st["step"])
    critics = {"lat": t5.LatentCritic(D_lat, "translation", cfg.aug_p[0]),
               "img": t5.PixelCritic(D_img, "color,translation,cutout", cfg.aug_p[0]),
               "T": t5.WindowCritic(D_T, "", 0.0)}
    emb_t = torch.from_numpy(emb)
    ar = torch.arange(cfg.batch)

    def windows(seq):
        return torch.stack([seq[:, k - cfg.window + 1:k + 1].flatten(1, 2) for k in range(cfg.ctx, T)],
                           1).flatten(0, 1)

    def flat_grad(loss, params):
        g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(g, params)])

    wm_params, img_params = list(G_wm.parameters()), list(G_img.parameters())
    for b in range(a.batches):
        z, segs = bank.sample_clips(cfg.batch, T)
        c = perturb(emb_t[segs], cfg.cond_noise)
        ctx_z = z[:, :cfg.ctx] + cfg.ctx_noise * torch.randn_like(z[:, :cfg.ctx])
        noise = torch.randn(cfg.batch, lc, ls, ls)
        zi = G_img(noise, torch.randn(cfg.batch, cfg.G_img.z_global_dim), c).float()
        preds, ctx_preds = G_wm.rollout_cached(ctx_z, cfg.roll, c, return_context=True)
        xi = vae.decode_normalized(zi).float()
        j, jp = torch.randint(T, (cfg.batch,)), torch.randint(cfg.roll, (cfg.batch,))
        with torch.no_grad():
            x_real_dec = vae.decode_normalized(z[ar, j]).float()
        fake_seq = torch.cat([z[:, :cfg.ctx], preds], 1)
        real = {"lat": torch.cat([z[ar, j], z[ar, cfg.ctx + jp]]), "img": x_real_dec, "win": windows(z)}
        fake = {"lat": torch.cat([zi, preds[ar, jp]]), "img": xi, "win": windows(fake_seq)}
        cond = {"lat": torch.cat([c, c]), "img": c, "T": c.repeat_interleave(cfg.roll, 0)}
        terms = {"mse": (preds - z[:, cfg.ctx:]).square().mean(),
                 "mse_ctx": (ctx_preds - z[:, 1:cfg.ctx]).square().mean(),
                 "ot": (zi - noise).square().mean()}
        for name, critic in critics.items():  # each critic's generator loss alone, as the stage's trainer computes it
            tr = AdversarialTrainer([CriticSlot(name, critic, None, gamma=1.0)], dev, amp=False, reg_every=8)
            terms[f"adv_{name}"] = tr.g_adversarial_loss(real, fake, cond)[0]
        copy_ctx = (z[:, :cfg.ctx - 1] - z[:, 1:cfg.ctx]).square().mean()
        copy_roll = (z[:, cfg.ctx - 1:cfg.ctx] - z[:, cfg.ctx:]).square().mean()
        print(f"batch {b}: context MSE {terms['mse_ctx']:.4f} (copy {copy_ctx:.4f}); rollout MSE "
              f"{terms['mse']:.4f} (copy {copy_roll:.4f}); "
              + " ".join(f"{k} {float(v):.3f}" for k, v in terms.items() if k.startswith("adv")))
        gw = {k: flat_grad(v, wm_params) for k, v in terms.items()}
        gi = {k: flat_grad(v, img_params) for k, v in terms.items()}
        print("   |grad| on G_wm : " + " ".join(f"{k} {float(v.norm()):.3g}" for k, v in gw.items()))
        print("   |grad| on G_img: " + " ".join(f"{k} {float(v.norm()):.3g}" for k, v in gi.items()))
        g_mse = gw["mse"] + gw["mse_ctx"]
        print("   cosine with G_wm's MSE gradient: " + " ".join(
            f"{k} {float(F.cosine_similarity(v, g_mse, dim=0)):.3f}" for k, v in gw.items() if k.startswith("adv")))


if __name__ == "__main__":
    main()
