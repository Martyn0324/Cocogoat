"""CPU bench for the Task 2/3 VAE recipe (small scale, real project components).

Mirrors cocogoat.tasks.task2_world.train_vae (L1 + LPIPS(VGG) + beta*KL + EQ-VAE + RpGAN adversarial term with
the VQGAN adaptive weight, AdamW(0.5, 0.9), grad clip 1.0, D with R1/R2 via AdversarialTrainer), but counts in
steps so variants are comparable. Evaluates on held-out images: PSNR, LPIPS, and FD in ResNet-18 feature space
(n = n_test) next to the FD noise floor between two disjoint real sets of the same size.
Saves the VAE with fitted latent statistics for the latent-GAN bench.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/user/Cocogoat")
sys.path.insert(0, str(Path(__file__).parent))

from gan_bench import PixelCritic, features, frechet  # noqa: E402

from cocogoat.data.augment import random_crops  # noqa: E402
from cocogoat.losses.gan import rpgan_g_loss  # noqa: E402
from cocogoat.losses.perceptual import PerceptualLoss  # noqa: E402
from cocogoat.metrics.video import psnr  # noqa: E402
from cocogoat.models.gan2d import Discriminator, DiscriminatorConfig  # noqa: E402
from cocogoat.models.vae import VAE, VAEConfig, kl_divergence  # noqa: E402
from cocogoat.nn import count_params  # noqa: E402
from cocogoat.tasks.task2_world import adaptive_weight  # noqa: E402
from cocogoat.train.adversarial import AdversarialTrainer, CriticSlot, make_adam, to_floats  # noqa: E402
from cocogoat.train.utils import cosine_interp, set_optimizer_hparams  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/claude-0/s/371080440901/scratchpad/data/anime64.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--channels", default="32,64,128,128")
    ap.add_argument("--blocks", default="1,1,1,1")
    ap.add_argument("--dec_channels", default="", help="decoder widths per level (asymmetric VAE); default = mirror")
    ap.add_argument("--dec_blocks", default="", help="decoder depths per level; default = mirror")
    ap.add_argument("--up", default="subpixel", choices=("subpixel", "resize"), help="decoder up-sampler")
    ap.add_argument("--latent", type=int, default=16)
    ap.add_argument("--expansion", type=float, default=2.0)
    ap.add_argument("--kernel", type=int, default=7)
    ap.add_argument("--attn", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, nargs=2, default=(2e-4, 2e-5))
    ap.add_argument("--kl", type=float, default=1e-3)
    ap.add_argument("--kl_warmup", type=float, default=0.15)
    ap.add_argument("--lpips", type=float, default=1.0)
    ap.add_argument("--eq", type=float, default=0.5)
    ap.add_argument("--eq_prob", type=float, default=0.5)
    ap.add_argument("--adv", type=float, default=0.1)
    ap.add_argument("--adv_start", type=float, default=0.35)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reseed", type=int, default=0,
                    help="1: reseed after building the models, so arms that differ only in architecture (e.g. --up) "
                         "train on the same batches (off by default: the earlier arms ran without it)")
    ap.add_argument("--stop_at", type=int, default=0,
                    help="stop after the evaluation at this step (the schedules still follow --steps); 0 = --steps")
    ap.add_argument("--grn", type=int, default=0, help="1: ConvNeXt V2's GRN in every ConvNeXt block (VAEConfig.grn)")
    ap.add_argument("--freeze_encoder", type=int, default=0,
                    help="1: decoder-only training (encoder frozen, its forward pass without gradients, no KL term); "
                         "copy another run's resume.pt into --out to branch from its checkpoint")
    ap.add_argument("--crop", type=int, default=0,
                    help="train on independent random crops of this size (0 = whole images; the critic is built at "
                         "the crop size, from the same per-resolution widths); evaluation always uses whole images")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    logf = open(out / "log.jsonl", "a")

    data = np.load(args.data)
    assert args.res == data.shape[1], "bench data must already be at --res"
    # keep the training images as uint8 (4x less memory than float32); convert per batch
    u8 = torch.from_numpy(np.ascontiguousarray(data)).permute(0, 3, 1, 2)
    to_f = lambda t: t.float() / 127.5 - 1  # noqa: E731
    x_test, x_train_u8 = to_f(u8[-args.n_test:]), u8[:-args.n_test]

    class _Train:  # float view on demand
        def __len__(self):
            return len(x_train_u8)

        def __getitem__(self, i):
            return to_f(x_train_u8[i])
    x_train = _Train()
    test_feat = features(x_test)
    floor = frechet(features(x_train[:args.n_test]), test_feat)  # FD between two disjoint real sets

    chans = tuple(int(c) for c in args.channels.split(","))
    blocks = tuple(int(b) for b in args.blocks.split(","))
    tup = lambda s_: tuple(int(c) for c in s_.split(",")) if s_ else None  # noqa: E731
    vcfg = VAEConfig(latent_channels=args.latent, channels=chans, blocks=blocks, mid_blocks=1, attn=bool(args.attn),
                     heads=4, expansion=args.expansion, kernel=args.kernel,
                     decoder_channels=tup(args.dec_channels), decoder_blocks=tup(args.dec_blocks), up=args.up,
                     grn=bool(args.grn))
    vae = VAE(vcfg)
    dch = {args.res >> i: min(32 << i, 128) for i in range(5) if (args.res >> i) >= 4}
    D = Discriminator(DiscriminatorConfig(resolution=args.crop or args.res, channels=dch, blocks=1, attn_res=(),
                                          expansion=2.0, mbstd_group=4))
    lp = PerceptualLoss("cpu")
    print(f"VAE {count_params(vae) / 1e6:.2f}M f{vcfg.downsample} latent {args.latent}x{args.res // vcfg.downsample}^2 "
          f"D {count_params(D) / 1e6:.2f}M FD floor {floor:.1f}", flush=True)
    opt = torch.optim.AdamW(vae.parameters(), lr=args.lr[0], betas=(0.5, 0.9), weight_decay=0.0)
    opt_D = make_adam(D.parameters(), args.lr[0], 0.99)
    critic = PixelCritic(D, "translation,cutout", 0.3)
    slot = CriticSlot("vaeD", critic, opt_D, gamma=args.gamma)
    trainer = AdversarialTrainer([slot], torch.device("cpu"), amp=False, reg_every=4)
    if args.freeze_encoder:
        vae.encoder.requires_grad_(False)
    if args.reseed:
        torch.manual_seed(args.seed + 1)

    @torch.no_grad()
    def evaluate(step):
        vae.eval()
        recs = torch.cat([vae(x_test[i:i + 250], sample=False)[0].clamp(-1, 1) for i in range(0, len(x_test), 250)])
        vae.train()
        p = psnr(recs, x_test).mean().item()
        lpv = float(np.mean([lp(recs[i:i + 250], x_test[i:i + 250]).item() for i in range(0, len(x_test), 250)]))
        fd = frechet(test_feat, features(recs))
        return dict(step=step, psnr=p, lpips=lpv, fd=fd, fd_floor=floor)

    t0, hist = time.time(), []
    start, resumed = 0, False
    ck = out / "resume.pt"
    if ck.exists():
        st = torch.load(ck, weights_only=False)
        vae.load_state_dict(st["vae"]); D.load_state_dict(st["D"])
        opt.load_state_dict(st["opt"]); opt_D.load_state_dict(st["opt_D"])
        torch.set_rng_state(st["rng"])
        # resume.pt is written after step N's evaluation and before its training step: redo that training step from
        # the saved random state, skipping the evaluation already logged, as the uninterrupted run continued (the
        # loop used to restart at N + 1: one update fewer, each later step drawing the previous step's random numbers)
        start, t0, resumed = st["step"], time.time() - st["elapsed"], True
        print(f"resumed at step {start} (its training step)", flush=True)
    if args.stop_at and start >= args.stop_at:  # its checkpoint is at (or past) the stop: nothing left to do
        print(f"already at --stop_at {args.stop_at}", flush=True)
        return
    for step in range(start, args.steps + 1):
        progress = step / args.steps
        if (step % args.eval_every == 0 or step == args.steps) and not (resumed and step == start):
            rec = evaluate(step)
            if hist:
                rec.update({k: float(np.mean([h[k] for h in hist if k in h])) for k in hist[-1]})
            rec.update(elapsed=time.time() - t0)
            hist = []
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
            if step == args.steps:
                break
            torch.save({"vae": vae.state_dict(), "D": D.state_dict(), "opt": opt.state_dict(),
                        "opt_D": opt_D.state_dict(), "step": step, "elapsed": time.time() - t0,
                        "rng": torch.get_rng_state()}, ck)
            if args.stop_at and step == args.stop_at:  # 0 (the default) = no stop (it stopped at step 0)
                break
        lr = cosine_interp(*args.lr, progress)
        set_optimizer_hparams(opt, lr=lr)
        set_optimizer_hparams(opt_D, lr=lr)
        xb = x_train[torch.randint(0, len(x_train), (args.batch,))]
        flip = torch.rand(args.batch) < 0.5
        xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        xb = random_crops(xb, args.crop)
        if args.freeze_encoder:  # decoder-only: the encoder's parameters have no gradient (AdamW skips them)
            with torch.no_grad():
                mean, logvar = vae.encode(xb)
                z = vae.reparameterize(mean, logvar)
            x_rec = vae.decode(z)
        else:
            x_rec, mean, logvar, z = vae(xb)
        rec_l1 = (xb - x_rec).abs().mean()
        lpv = lp(x_rec, xb)
        kl = kl_divergence(mean, logvar)
        beta = 0.0 if args.freeze_encoder else args.kl * min(1.0, progress / max(args.kl_warmup, 1e-8))
        nll = rec_l1 + args.lpips * lpv
        loss = nll + beta * kl
        st = {"rec_l1": float(rec_l1), "lp": float(lpv), "kl": float(kl), "post_std": float((0.5 * logvar).exp().mean())}
        if args.eq > 0 and torch.rand(()) < args.eq_prob:
            x_half = vae.decode(F.avg_pool2d(z, 2))
            target = F.interpolate(xb, scale_factor=0.5, mode="bilinear", antialias=True, align_corners=False)
            loss = loss + args.eq * ((x_half - target).abs().mean() + args.lpips * lp(x_half, target))
        adv_on = args.adv > 0 and progress >= args.adv_start
        if adv_on:
            for p_ in D.parameters():
                p_.requires_grad_(False)
            lr_ = D(critic.encode({"img": xb})["img"]).detach()
            lf_ = D(critic.encode({"img": x_rec})["img"])
            g_adv = rpgan_g_loss(lr_, lf_)
            w = adaptive_weight(nll, g_adv, vae.decoder.out.weight) * args.adv
            loss = loss + w * g_adv
            st.update(g_adv=float(g_adv), adv_w=float(w))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        opt.step()
        if adv_on:
            ds = to_floats(trainer.d_step({"img": xb}, {"img": x_rec.detach()}, None, step))
            st.update({"d_loss": ds["vaeD/d_loss"], "d_gap": ds["vaeD/gap"]})
        hist.append(st)
    vae.eval()
    vae.fit_latent_stats(x_train[i:i + 500] for i in range(0, 4000, 500))
    torch.save({"vae": vae.state_dict(), "vae_config": dataclasses.asdict(vcfg)}, out / "vae.pt")


if __name__ == "__main__":
    main()
