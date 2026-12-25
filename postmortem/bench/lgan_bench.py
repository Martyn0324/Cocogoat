"""CPU bench for the Task 3 latent GAN (z -> G -> z' -> frozen decoder -> D), real project components.

Same training step as cocogoat.tasks.task3_latent_gan.train_latent_gan (critic step on decoded posterior samples vs
decoded fakes + latent critic; generator step through the frozen decoder; OT penalty; EMA; Task 3 schedules
compressed into --steps). Unconditional (anime faces). Logs every --eval_every steps:
  FD / precision / recall (ResNet-18 features, 64 px) of decoded EMA fakes vs held-out reals and vs decoded
  held-out reals (the VAE ceiling is reported once as fd_vae = FD(decoded held-out reals, held-out reals)),
  paired-logit stats per critic.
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
from cocogoat.models.vae import load_vae  # noqa: E402
from cocogoat.nn import count_params  # noqa: E402
from cocogoat.tasks.task3_latent_gan import LatentCritic  # noqa: E402
from cocogoat.train.adversarial import AdversarialTrainer, CriticSlot, make_adam, to_floats  # noqa: E402
from cocogoat.train.utils import EMA, cosine_interp, ema_beta, log_cosine_interp, set_optimizer_hparams  # noqa: E402


def main():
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
    args = ap.parse_args()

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

    def sample_real(b):
        idx = torch.randint(0, len(lat_mean), (b,))
        return lat_mean[idx] + torch.randn(b, lc, ls, ls) * lat_logstd[idx].exp()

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
                    hf_fake=hf_fraction(zf[:2000]), hf_real=hf_fraction(lat_mean[:2000]))

    def batch(z):
        d = {"lat": z}
        if "img" in crits:
            d["img"] = vae.decode_normalized(z)
        return d

    t0, hist = time.time(), []
    start = 0
    ck = out / "resume.pt"
    if ck.exists():  # resume after an interrupted run
        st = torch.load(ck, weights_only=False)
        G.load_state_dict(st["G"]); G_ema.model.load_state_dict(st["G_ema"]); opt_G.load_state_dict(st["opt_G"])
        for sl in slots:
            sl.critic.D.load_state_dict(st["D_" + sl.name]); sl.opt.load_state_dict(st["opt_" + sl.name])
        torch.set_rng_state(st["rng"])
        start, t0 = st["step"] + 1, time.time() - st["elapsed"]
        print(f"resumed at step {start}", flush=True)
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
        if step % args.eval_every == 0:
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
            torch.save(st, ck)
        with torch.no_grad():
            real = batch(sample_real(args.batch))
            fake = batch(generate(G, args.batch)[0])
        ds = trainer.d_step(real, fake, None, step)
        with torch.no_grad():
            real = batch(sample_real(args.batch))
        z_fake, z_in = generate(G, args.batch)
        adv, gs = trainer.g_adversarial_loss(real, batch(z_fake), None)
        ot = (z_fake - z_in).square().mean()
        loss = adv + ot_w * ot
        opt_G.zero_grad(set_to_none=True)
        loss.backward()
        opt_G.step()
        G_ema.update(G, ema_beta(args.batch, cosine_interp(*args.ema_kimg, progress), (step + 1) * args.batch))
        st = to_floats({**ds, **gs})
        st = {k: v for k, v in st.items() if k.endswith(("d_loss", "g_loss", "gap", "pair_std", "logit_mean"))}
        st["ot"] = float(ot)
        hist.append(st)
    torch.save({"G": G.state_dict(), "G_ema": G_ema.model.state_dict()}, out / "final.pt")


if __name__ == "__main__":
    main()
