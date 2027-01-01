"""CPU bench for the Task 3 latent GAN (z -> G -> z' -> frozen decoder -> D), real project components.

Same training step as cocogoat.tasks.task3_latent_gan.train_latent_gan (critic step on decoded posterior samples vs
decoded fakes + latent critic; generator step through the frozen decoder; OT penalty; EMA; Task 3 schedules
compressed into --steps). Unconditional (anime faces). Logs every --eval_every steps:
  FD / precision / recall (ResNet-18 features, 64 px) of decoded EMA fakes vs held-out reals and vs decoded
  held-out reals (the VAE ceiling is reported once as fd_vae = FD(decoded held-out reals, held-out reals)),
  paired-logit stats per critic.
Options for the decoder questions (postmortem, Task 3): --img_real pixels gives the image critic the training
images as reals instead of decoded posterior samples; --dec_ft 1 fine-tunes the decoder in this stage (encoder
frozen, so the latent space does not move): its adversarial gradient from the generator's samples is scaled at
the last layer to --dec_adv x a reconstruction anchor's (L1 + LPIPS on posterior samples of training images; the
VQGAN adaptive weight of the VAE recipe), and each evaluation adds the tuned decoder's own reconstruction FD and
PSNR on held-out images (fd_rec, psnr_rec; the frozen decoder's FD is fd_vae). --dec_adv with two values follows a
cosine from the first (step 0) to the second (last step): --dec_adv 0 0.2 trains the decoder on the anchor alone at
first and raises its adversarial part as the generator trains (the user's schedule; average 0.1 over the run).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/user/Cocogoat")
sys.path.insert(0, str(Path(__file__).parent))

from gan_bench import PixelCritic, features, frechet, prec_recall  # noqa: E402

from cocogoat.models.gan2d import Discriminator, DiscriminatorConfig  # noqa: E402
from cocogoat.models.latent_gan import LatentGenerator, LatentGeneratorConfig  # noqa: E402
from cocogoat.losses.perceptual import PerceptualLoss  # noqa: E402
from cocogoat.models.vae import load_vae  # noqa: E402
from cocogoat.nn import count_params  # noqa: E402
from cocogoat.tasks.task3_latent_gan import LatentCritic  # noqa: E402
from cocogoat.train.adversarial import AdversarialTrainer, CriticSlot, make_adam, to_floats  # noqa: E402
from cocogoat.train.utils import EMA, cosine_interp, ema_beta, log_cosine_interp, set_optimizer_hparams  # noqa: E402


def dec_adv_at(values, progress):
    """The decoder's adversarial / anchor ratio at ``progress`` (0 at the first step, 1 at the last): one value is a
    constant; two values [start, end] follow a cosine from start to end."""
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return cosine_interp(values[0], values[1], progress)
    raise ValueError(f"--dec_adv takes one or two values, got {len(values)}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/claude-0/s/371080440901/scratchpad/data/anime64.npy")
    ap.add_argument("--vae", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--g_width", type=int, default=128)
    ap.add_argument("--g_depth", type=int, default=4)
    ap.add_argument("--g_attn_every", type=int, default=2)
    ap.add_argument("--critics", default="img,lat")
    ap.add_argument("--d_width", type=int, default=128)
    ap.add_argument("--d_attn", type=int, default=1, help="attention in the critics at 8 px")
    ap.add_argument("--mbstd", type=int, default=4)
    ap.add_argument("--lr", type=float, nargs=2, default=(2e-4, 5e-5))
    ap.add_argument("--beta2", type=float, nargs=2, default=(0.9, 0.99))
    ap.add_argument("--gamma_img", type=float, nargs=2, default=(2.0, 0.2))
    ap.add_argument("--gamma_lat", type=float, nargs=2, default=(1.0, 0.1))
    ap.add_argument("--ot", type=float, nargs=2, default=(0.1, 0.01))
    ap.add_argument("--aug_p", type=float, nargs=2, default=(0.2, 0.6))
    ap.add_argument("--aug_policy", default="color,translation,cutout")
    ap.add_argument("--lat_aug_policy", default="translation")
    ap.add_argument("--reg_every", type=int, default=8)
    ap.add_argument("--ema_kimg", type=float, nargs=2, default=(1.0, 30.0))
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_n", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img_real", default="decoded", choices=("decoded", "pixels"),
                    help="the image critic's reals: decoded posterior samples (Task 3) or the training images")
    ap.add_argument("--dec_ft", type=int, default=0, help="1: fine-tune the decoder in this stage (encoder frozen)")
    ap.add_argument("--dec_lr", type=float, default=2e-5, help="decoder AdamW(0.5, 0.9) lr (the VAE recipe's last)")
    ap.add_argument("--dec_adv", type=float, nargs="+", default=[0.1],
                    help="decoder: adversarial / anchor gradient-norm ratio at its last layer (VAE recipe: 0.1); "
                         "two values: a cosine from the first (step 0) to the second (last step)")
    ap.add_argument("--dec_lpips", type=float, default=1.0, help="LPIPS weight in the anchor (VAE recipe: 1.0)")
    return ap


def main():
    args = build_parser().parse_args()
    dec_adv_at(args.dec_adv, 0.0)  # refuses more than two values

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    logf = open(out / "log.jsonl", "a")

    vae = load_vae(args.vae).requires_grad_(False).eval()
    data = np.load(args.data, mmap_mode="r")
    res = data.shape[1]
    lc, ls = vae.cfg.latent_channels, res // vae.cfg.downsample
    cache = Path(args.vae).with_suffix(f".latcache_n{args.n_test}.pt")  # encoded dataset, reused across runs

    @torch.no_grad()
    def encode_all(imgs, mirror):
        means, logstds = [], []
        for flip in ((False, True) if mirror else (False,)):
            for i in range(0, len(imgs), 250):
                b = imgs[i:i + 250]
                m, lv = vae.encode(b.flip(3) if flip else b)
                means.append(vae.normalize(m))
                logstds.append(0.5 * lv - vae.latent_std.log().view(1, -1, 1, 1))
        return torch.cat(means), torch.cat(logstds)

    @torch.no_grad()
    def decode_batched(z):
        return torch.cat([vae.decode_normalized(z[i:i + 250]).clamp(-1, 1) for i in range(0, len(z), 250)])

    t0 = time.time()
    if cache.exists():
        c = torch.load(cache, weights_only=False)
    else:
        x = torch.from_numpy(np.ascontiguousarray(data)).permute(0, 3, 1, 2).float() / 127.5 - 1
        x_test, x_train = x[-args.n_test:], x[:-args.n_test]
        lat_mean, lat_logstd = encode_all(x_train, mirror=True)
        test_mean, _ = encode_all(x_test, mirror=False)
        test_feat = features(x_test)
        dec_test_feat = features(decode_batched(test_mean))
        c = dict(lat_mean=lat_mean, lat_logstd=lat_logstd, test_feat=test_feat, dec_test_feat=dec_test_feat,
                 fd_vae=frechet(test_feat, dec_test_feat), fd_floor=frechet(features(x_train[:args.n_test]), test_feat))
        torch.save(c, cache)
        del x, x_test, x_train  # ~1 GB of float images, not needed after encoding
    lat_mean, lat_logstd, test_feat, dec_test_feat = c["lat_mean"], c["lat_logstd"], c["test_feat"], c["dec_test_feat"]
    fd_vae, fd_floor = c["fd_vae"], c["fd_floor"]
    del c
    print(f"latents {lc}x{ls}x{ls}; posterior std {lat_logstd.exp().mean():.3f}; fd_vae {fd_vae:.1f} "
          f"fd_floor {fd_floor:.1f} ({time.time() - t0:.0f}s)", flush=True)

    n_train = len(data) - args.n_test  # the latent bank holds [training images; their mirror images]
    to_f = lambda u: torch.from_numpy(np.ascontiguousarray(u)).permute(0, 3, 1, 2).float() / 127.5 - 1  # noqa: E731

    def sample_real(b):
        """Posterior samples of training images and the images themselves (mirrored like their latents)."""
        idx = torch.randint(0, len(lat_mean), (b,))
        z = lat_mean[idx] + torch.randn(b, lc, ls, ls) * lat_logstd[idx].exp()
        x = to_f(data[(idx % n_train).numpy()]) if args.img_real == "pixels" or args.dec_ft else None
        if x is not None:
            x = torch.where((idx >= n_train)[:, None, None, None], x.flip(3), x)
        return z, x

    lp, opt_dec = None, None
    if args.dec_ft:
        vae.decoder.requires_grad_(True)
        opt_dec = torch.optim.AdamW(vae.decoder.parameters(), lr=args.dec_lr, betas=(0.5, 0.9), weight_decay=0.0)
        lp = PerceptualLoss("cpu")
        x_test_px = to_f(data[-args.n_test:][:500])
        c_test_mean = encode_all(to_f(data[-args.n_test:]), mirror=False)[0]  # held-out latents (frozen encoder)

    gcfg = LatentGeneratorConfig(latent_channels=lc, latent_size=ls, z_global_dim=32, w_dim=128, cond_dim=32,
                                 width=args.g_width, depth=args.g_depth, heads=4, expansion=2.0,
                                 attn_every=args.g_attn_every)
    G = LatentGenerator(gcfg)
    G_ema = EMA(G)
    opt_G = make_adam(G.parameters(), args.lr[0], args.beta2[0])
    w = args.d_width
    attn = (8,) if args.d_attn else ()
    critics = [c for c in args.critics.split(",") if c]
    slots, crits = [], {}
    if "img" in critics:
        D_img = Discriminator(DiscriminatorConfig(resolution=res, channels={64: w // 4, 32: w // 2, 16: w, 8: w, 4: w},
                                                  blocks=1, attn_res=attn, heads=4, expansion=2.0,
                                                  mbstd_group=args.mbstd))
        crits["img"] = PixelCritic(D_img, args.aug_policy, args.aug_p[0])
        slots.append(CriticSlot("img", crits["img"], make_adam(D_img.parameters(), args.lr[0], args.beta2[0]),
                                gamma=args.gamma_img[0]))
    if "lat" in critics:
        chans = {s: w for s in (16, 8, 4) if s <= ls}
        D_lat = Discriminator(DiscriminatorConfig(resolution=ls, in_channels=lc, channels=chans, blocks=1,
                                                  attn_res=attn if ls >= 8 else (), heads=4, expansion=2.0,
                                                  mbstd_group=args.mbstd))
        crits["lat"] = LatentCritic(D_lat, args.lat_aug_policy, args.aug_p[0])
        slots.append(CriticSlot("lat", crits["lat"], make_adam(D_lat.parameters(), args.lr[0], args.beta2[0]),
                                gamma=args.gamma_lat[0]))
    trainer = AdversarialTrainer(slots, torch.device("cpu"), amp=False, reg_every=args.reg_every)
    print(f"G {count_params(G) / 1e6:.2f}M " + " ".join(
        f"D_{s.name} {count_params(s.critic) / 1e6:.2f}M" for s in slots), flush=True)

    def generate(model, b):
        z = torch.randn(b, lc, ls, ls)
        return model(z, torch.randn(b, gcfg.z_global_dim)), z

    @torch.no_grad()
    def hf_fraction(z):
        """Share of (mean-removed) spectral energy above half the Nyquist radius, per latent map, averaged."""
        z = z.float() - z.float().mean(dim=(2, 3), keepdim=True)
        e = torch.fft.fft2(z).abs().square()
        h, w = z.shape[-2:]
        fy = torch.fft.fftfreq(h).abs().view(-1, 1)
        fx = torch.fft.fftfreq(w).abs().view(1, -1)
        hi = ((fy ** 2 + fx ** 2).sqrt() > 0.25).float()
        return ((e * hi).sum(dim=(2, 3)) / e.sum(dim=(2, 3)).clamp_min(1e-12)).mean().item()

    def evaluate(step):
        G_ema.model.eval()
        zf = torch.cat([generate(G_ema.model, 500)[0] for _ in range(args.eval_n // 500)])
        ff = features(decode_batched(zf))
        p, rc = prec_recall(test_feat[:2000], ff[:2000])
        pd, rd = prec_recall(dec_test_feat[:2000], ff[:2000])
        return dict(step=step, fd=frechet(test_feat, ff), precision=p, recall=rc,
                    fd_dec=frechet(dec_test_feat, ff), precision_dec=pd, recall_dec=rd, fd_vae=fd_vae,
                    lat_std_fake=zf.std().item(), lat_std_real=lat_mean[:2000].std().item(),
                    hf_fake=hf_fraction(zf[:2000]), hf_real=hf_fraction(lat_mean[:2000]), **dec_eval())

    @torch.no_grad()
    def dec_eval():
        """The tuned decoder's reconstructions of held-out images (posterior means): FD vs the images, PSNR."""
        if not args.dec_ft:
            return {}
        recs = decode_batched(c_test_mean)
        mse = (recs[:500] - x_test_px).square().mean(dim=(1, 2, 3))
        return dict(fd_rec=frechet(test_feat, features(recs)), psnr_rec=(10 * torch.log10(4.0 / mse)).mean().item())

    def batch(z, x=None):
        d = {"lat": z}
        if "img" in crits:
            d["img"] = x if x is not None and args.img_real == "pixels" else vae.decode_normalized(z)
        return d

    t0, hist = time.time(), []
    start, resumed = 0, False
    ck = out / "resume.pt"
    if ck.exists():  # resume after an interrupted run
        st = torch.load(ck, weights_only=False)
        G.load_state_dict(st["G"]); G_ema.model.load_state_dict(st["G_ema"]); opt_G.load_state_dict(st["opt_G"])
        if args.dec_ft:
            vae.decoder.load_state_dict(st["decoder"]); opt_dec.load_state_dict(st["opt_dec"])
        for sl in slots:
            sl.critic.D.load_state_dict(st["D_" + sl.name]); sl.opt.load_state_dict(st["opt_" + sl.name])
        torch.set_rng_state(st["rng"])
        # resume.pt is written after step N's evaluation and before its training step: redo that training step from
        # the saved random state, skipping the evaluation already logged, as the uninterrupted run continued (the
        # loop used to restart at N + 1: one update fewer, each later step drawing the previous step's random numbers)
        start, t0, resumed = st["step"], time.time() - st["elapsed"], True
        print(f"resumed at step {start} (its training step)", flush=True)
    for step in range(start, args.steps + 1):
        progress = step / args.steps
        lr = cosine_interp(*args.lr, progress)
        beta2 = cosine_interp(*args.beta2, progress)
        for s in slots:
            s.gamma = log_cosine_interp(*(args.gamma_img if s.name == "img" else args.gamma_lat), progress)
        for c in crits.values():
            c.p = cosine_interp(*args.aug_p, progress)
        ot_w = log_cosine_interp(*args.ot, progress) if max(args.ot) > 0 else 0.0
        for opt in [opt_G] + [s.opt for s in slots]:
            set_optimizer_hparams(opt, lr=lr, beta2=beta2)
        if step % args.eval_every == 0 and not (resumed and step == start):
            rec = evaluate(step)
            if hist:
                rec.update({k: float(np.mean([h[k] for h in hist])) for k in hist[0]})
            rec.update(elapsed=time.time() - t0, ot_w=ot_w, aug_p=next(iter(crits.values())).p, lr=lr)
            hist = []
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
            if step == args.steps:
                break
            st = {"G": G.state_dict(), "G_ema": G_ema.model.state_dict(), "opt_G": opt_G.state_dict(), "step": step,
                  "elapsed": time.time() - t0, "rng": torch.get_rng_state()}
            for sl in slots:
                st["D_" + sl.name], st["opt_" + sl.name] = sl.critic.D.state_dict(), sl.opt.state_dict()
            if args.dec_ft:
                st["decoder"], st["opt_dec"] = vae.decoder.state_dict(), opt_dec.state_dict()
            torch.save(st, ck)
        with torch.no_grad():
            real = batch(*sample_real(args.batch))
            fake = batch(generate(G, args.batch)[0])
        ds = trainer.d_step(real, fake, None, step)
        with torch.no_grad():
            real = batch(*sample_real(args.batch))
        z_fake, z_in = generate(G, args.batch)
        adv, gs = trainer.g_adversarial_loss(real, batch(z_fake), None)
        ot = (z_fake - z_in).square().mean()
        loss = adv + ot_w * ot
        opt_G.zero_grad(set_to_none=True)
        if args.dec_ft:
            opt_dec.zero_grad(set_to_none=True)
        loss.backward()
        dec_st = {}
        if args.dec_ft:  # the decoder's adversarial gradient (from the generator's samples), balanced by an anchor
            last = vae.decoder.out.weight
            g_adv_last = last.grad.detach().clone()
            z_r, x_r = sample_real(args.batch)
            x_rec = vae.decode_normalized(z_r)
            rec = (x_rec - x_r).abs().mean() + args.dec_lpips * lp(x_rec, x_r)
            g_rec_last = torch.autograd.grad(rec, last, retain_graph=True)[0]
            ratio = float((g_rec_last.norm() / (g_adv_last.norm() + 1e-4)).clamp(0.0, 1e4))
            w_dec = dec_adv_at(args.dec_adv, progress) * ratio
            for p_ in vae.decoder.parameters():
                if p_.grad is not None:
                    p_.grad.mul_(w_dec)
            rec.backward()
            torch.nn.utils.clip_grad_norm_(vae.decoder.parameters(), 1.0)
            opt_dec.step()
            dec_st = {"dec_rec": float(rec), "dec_w": w_dec}
            if len(args.dec_adv) == 2:
                dec_st["dec_adv"] = dec_adv_at(args.dec_adv, progress)
        opt_G.step()
        G_ema.update(G, ema_beta(args.batch, cosine_interp(*args.ema_kimg, progress), (step + 1) * args.batch))
        st = to_floats({**ds, **gs})
        st = {k: v for k, v in st.items() if k.endswith(("d_loss", "g_loss", "gap", "pair_std", "logit_mean"))}
        st["ot"] = float(ot)
        st.update(dec_st)
        hist.append(st)
    final = {"G": G.state_dict(), "G_ema": G_ema.model.state_dict()}
    if args.dec_ft:
        final["decoder"] = vae.decoder.state_dict()
    torch.save(final, out / "final.pt")


if __name__ == "__main__":
    main()
