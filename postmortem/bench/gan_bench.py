"""CPU test bench for the Task 1 GAN recipe (small scale, real project components).

Runs the project's Generator / Discriminator / AdversarialTrainer / DiffAugment / EMA with
the Task 1 schedules compressed into ``--steps`` and logs, every ``--eval_every`` steps:
  * FD and precision/recall (k=3) in ResNet-18 (ImageNet) feature space, vs held-out reals
  * D diagnostics without augmentation: mean/std of logits on train reals, held-out reals,
    fakes; the overfitting gap E[D(train)] - E[D(held-out)]
  * paired-logit statistics as logged by the trainer (d_loss, g_loss, gap)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/user/Cocogoat")

from cocogoat.data.augment import diff_augment  # noqa: E402
from cocogoat.nn.layers import normalize_2nd_moment  # noqa: E402
from cocogoat.models.gan2d import Discriminator, DiscriminatorConfig, Generator, GeneratorConfig  # noqa: E402
from cocogoat.nn import count_params  # noqa: E402
from cocogoat.train.adversarial import AdversarialTrainer, Critic, CriticSlot, make_adam, to_floats  # noqa: E402
from cocogoat.train.utils import EMA, cosine_interp, ema_beta, log_cosine_interp, set_optimizer_hparams  # noqa: E402


class PixelCritic(Critic):
    keys = ("img",)

    def __init__(self, D, policy, p):
        super().__init__()
        self.D, self.policy, self.p = D, policy, p

    def encode(self, sample):
        return {"img": diff_augment(sample["img"], self.policy, self.p)}

    def head(self, enc, cond):
        return self.D(enc["img"], cond)


# ------------------------------------------------------------------------------------------
_FEAT = None


def feat_net():
    global _FEAT
    if _FEAT is None:
        import torchvision
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        _FEAT = m.eval()
    return _FEAT


@torch.no_grad()
def features(x: torch.Tensor, bs: int = 250) -> np.ndarray:
    """x: float [-1,1] NCHW -> 512-d ResNet-18 features at 64 px."""
    net = feat_net()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(x), bs):
        b = x[i:i + bs].float().clamp(-1, 1) * 0.5 + 0.5
        if b.shape[-1] != 64:
            b = F.interpolate(b, size=64, mode="bilinear", align_corners=False, antialias=True)
        out.append(net((b - mean) / std).numpy().astype(np.float64))
    return np.concatenate(out)


def frechet(f1: np.ndarray, f2: np.ndarray) -> float:
    sys.path.insert(0, "/home/user/Cocogoat")
    from cocogoat.metrics.fid import frechet_distance
    return float(frechet_distance(f1.mean(0), np.cov(f1, rowvar=False), f2.mean(0), np.cov(f2, rowvar=False)))


def prec_recall(real: np.ndarray, fake: np.ndarray, k: int = 3) -> tuple[float, float]:
    r = torch.from_numpy(real).float()
    f = torch.from_numpy(fake).float()

    def radii(a):
        d = torch.cdist(a, a)
        return d.kthvalue(k + 1, dim=1).values

    rr, rf = radii(r), radii(f)
    d_fr = torch.cdist(f, r)
    precision = (d_fr <= rr[None, :]).any(dim=1).float().mean().item()
    recall = (d_fr.T <= rf[None, :]).any(dim=1).float().mean().item()
    return precision, recall


# ------------------------------------------------------------------------------------------
class TGenerator(Generator):
    """Generator whose class input is scaled by cond_scale (0 = unconditional). The first mapping layer is linear,
    so W [z; s e(c)] = W_z z + s W_e e(c): the paper's 'lambda_t * FC(E(c)) added to the first mapping layer'.
    cond_scale is the base class's buffer (1 at construction; a class attribute here, as before the Task 1 port
    gave Generator the buffer, makes register_buffer refuse the name and the bench fail to build G)."""

    def mapping_w(self, z, c=None):
        parts = [normalize_2nd_moment(z)]
        if self.cond.enabled:
            parts.append(self.cond_scale * normalize_2nd_moment(self.cond(c)))
        return self.mapping(torch.cat(parts, dim=1))


class TDiscriminator(Discriminator):
    """Projection discriminator with the class term scaled by proj_scale (0 = unconditional).

    two_branch (Shahbazi et al. 2022, Eq. 3): the unconditional score psi(phi) and the class score <e(c), phi>
    are returned as two columns and get separate losses, L = L_uc + lambda * L_c (see weighted_losses), instead of
    one summed logit."""
    proj_scale = 1.0
    two_branch = False

    def forward(self, x, c=None):
        phi = self.features(x)
        logit = self.out(phi).squeeze(1)
        if self.cmap.enabled and c is not None:
            proj = (phi * self.cmap(c)).sum(dim=1) / math.sqrt(self.feat_dim)
            if self.two_branch:
                return torch.stack([logit, proj], dim=1)
            logit = logit + self.proj_scale * proj
        return logit


def weighted_losses(D):
    """Patch the trainer's RpGAN losses and R1/R2 for a two-branch critic: L_uc + lambda * L_c (lambda read from
    D.proj_scale at call time); the gradient penalty is taken on psi + lambda * class score."""
    import torch.nn.functional as F_
    import cocogoat.train.adversarial as adv
    gp = adv.gradient_penalty

    def two(fn):
        def loss(lr_, lf_):
            if lr_.dim() == 1:
                return fn(lr_, lf_)
            return fn(lr_[:, 0], lf_[:, 0]) + D.proj_scale * fn(lr_[:, 1], lf_[:, 1])
        return loss

    adv.rpgan_d_loss = two(lambda r, f: F_.softplus(f.float() - r.float()).mean())
    adv.rpgan_g_loss = two(lambda r, f: F_.softplus(r.float() - f.float()).mean())
    adv.gradient_penalty = lambda lg, inp: gp(lg if lg.dim() == 1 else lg[:, 0] + D.proj_scale * lg[:, 1], inp)


@torch.no_grad()
def probe_aug(D, G, sample_real, K, prior, args, step, n=512, draws=8):
    """Logit noise injected by each augmentation, against the critic's real/fake signal.

    For reals x: per-sample std over `draws` augmentation draws of D(aug(x)) (p = 1, one op family at a time),
    and the mean logit shift. Signal: std of D over reals, and the real-fake pair difference without augmentation.
    """
    torch.manual_seed(123)
    xr, yr = sample_real(n)
    xf = G(torch.randn(n, 64), yr)  # fakes paired with the reals' labels
    lr_, lf_ = D(xr, yr), D(xf, yr)
    d = lr_ - lf_
    res = {"step": step, "std_real": lr_.std().item(), "std_fake": lf_.std().item(), "gap_noaug": d.mean().item(),
           "absdiff_noaug": d.abs().mean().item(), "pair_std_noaug": d.std().item()}
    for pol in ("color", "translation", "cutout", "color,translation,cutout"):
        logits = torch.stack([D(diff_augment(xr, pol, 1.0), yr) for _ in range(draws)])
        res[f"noise[{pol}]"] = logits.std(0).mean().item()
        res[f"shift[{pol}]"] = (logits.mean(0) - lr_).mean().item()
    p = cosine_interp(*args.aug_p, step / args.steps)
    ar = torch.stack([D(diff_augment(xr, args.aug_policy, p), yr) for _ in range(draws)])
    af = torch.stack([D(diff_augment(xf, args.aug_policy, p), yr) for _ in range(draws)])
    da = ar - af
    res.update(p_train=p, gap_train_aug=da.mean().item(), absdiff_train_aug=da.abs().mean().item(),
               pair_std_train_aug=da.std().item(),
               d_loss_train_aug=F.softplus(-da).mean().item(), d_loss_noaug=F.softplus(-d).mean().item())
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/claude-0/s/371080440901/scratchpad/data/anime64.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--width", type=int, default=128, help="channels at 4/8 px")
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--g_attn", type=str, default="8")
    ap.add_argument("--d_attn", type=str, default="8")
    ap.add_argument("--mbstd", type=int, default=4)
    ap.add_argument("--lr", type=float, nargs=2, default=(2e-4, 5e-5))
    ap.add_argument("--beta2", type=float, nargs=2, default=(0.9, 0.99))
    ap.add_argument("--gamma", type=float, nargs=2, default=(2.0, 2.0))
    ap.add_argument("--aug_p", type=float, nargs=2, default=(0.2, 0.6))
    ap.add_argument("--aug_policy", default="color,translation,cutout")
    ap.add_argument("--reg_every", type=int, default=8)
    ap.add_argument("--r2", type=int, default=1)
    ap.add_argument("--ema_kimg", type=float, nargs=2, default=(1.0, 30.0))
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_n", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--probe_aug", type=int, default=0,
                    help="load resume.pt, measure how much each augmentation moves the critic's logits, then exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--xflip", type=int, default=1)
    ap.add_argument("--classes", type=int, default=0, help="k-means pseudo-classes on ResNet-18 features (0 = off)")
    ap.add_argument("--class_groups", type=int, default=0, help="batches of same-class groups of this size")
    ap.add_argument("--mbstd_same_class", type=int, default=0,
                    help="tile the batch's class list so every minibatch-std group (samples i, i+n/g, ...) shares "
                         "one class: lets the critic see within-class diversity")
    ap.add_argument("--ms_weight", type=float, default=0.0, help="mode-seeking (diversity) term weight")
    ap.add_argument("--transition", type=float, nargs=2, default=None,
                    help="transitional conditioning (Shahbazi et al. 2022): class input of G and projection term of D "
                         "scaled by lambda ramping 0->1 between these fractions of training")
    ap.add_argument("--transition_mode", default="paper", choices=("paper", "sum"),
                    help="paper: separate unconditional and class losses, L_uc + lambda L_c (their Eq. 3); "
                         "sum: one projection logit psi + lambda <e, phi>")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    logf = open(out / "log.jsonl", "a")

    data = np.load(args.data)
    x = torch.from_numpy(data).permute(0, 3, 1, 2).float() / 127.5 - 1
    if args.res != x.shape[-1]:
        x = F.interpolate(x, size=args.res, mode="bilinear", align_corners=False, antialias=True)
    x_test = x[-args.n_test:]
    x_train = x[:args.n_train]
    test_feat = features(x_test)
    K = args.classes
    y_train = None
    if K:
        from sklearn.cluster import KMeans
        train_feat = features(x_train)
        km = KMeans(n_clusters=K, n_init=4, random_state=0).fit(train_feat)
        y_train = torch.from_numpy(km.labels_).long()
        y_test = torch.from_numpy(km.predict(test_feat)).long()
        prior = torch.bincount(y_train, minlength=K).float()
        prior = prior / prior.sum()
        print("class sizes", torch.bincount(y_train, minlength=K).tolist(), flush=True)

    r = args.res
    w = args.width
    chans = {4: w, 8: w, 16: max(w // 2, 32), 32: max(w // 4, 32), 64: max(w // 8, 32)}
    chans = {k: v for k, v in chans.items() if k <= r}
    g_attn = tuple(int(a) for a in args.g_attn.split(",") if a)
    d_attn = tuple(int(a) for a in args.d_attn.split(",") if a)
    G = TGenerator(GeneratorConfig(resolution=r, z_dim=64, w_dim=128, cond_dim=128 if K else 64, num_classes=K,
                                  blocks=args.blocks, channels=chans, attn_res=g_attn, heads=4, expansion=2.0))
    D = TDiscriminator(DiscriminatorConfig(resolution=r, blocks=args.blocks, channels=chans, attn_res=d_attn,
                                          heads=4, expansion=2.0, mbstd_group=args.mbstd, num_classes=K))
    G_ema = EMA(G)
    opt_G = make_adam(G.parameters(), args.lr[0], args.beta2[0])
    opt_D = make_adam(D.parameters(), args.lr[0], args.beta2[0])
    if args.transition and args.transition_mode == "paper" and K:
        D.two_branch = True
        weighted_losses(D)
    critic = PixelCritic(D, args.aug_policy, args.aug_p[0])
    slot = CriticSlot("img", critic, opt_D, gamma=args.gamma[0], r2=bool(args.r2))
    trainer = AdversarialTrainer([slot], torch.device("cpu"), amp=False, reg_every=args.reg_every)
    print(f"G {count_params(G) / 1e6:.2f}M D {count_params(D) / 1e6:.2f}M", flush=True)

    by_class = [torch.nonzero(y_train == k).flatten() for k in range(K)] if K else None

    def sample_real(n):
        if K and args.mbstd_same_class:  # class list of length n // g tiled g times (MinibatchStd groups by stride)
            g = args.mbstd
            cls = torch.multinomial(prior, n // g, replacement=True).repeat(g)
            idx = torch.stack([by_class[k][torch.randint(0, len(by_class[k]), ())] for k in cls.tolist()])
        elif K and args.class_groups:  # n // g classes drawn from the prior, g images of each
            g = args.class_groups
            cls = torch.multinomial(prior, n // g, replacement=True)
            idx = torch.cat([by_class[k][torch.randint(0, len(by_class[k]), (g,))] for k in cls.tolist()])
        else:
            idx = torch.randint(0, len(x_train), (n,))
        b = x_train[idx]
        if args.xflip:
            flip = torch.rand(n) < 0.5
            b = torch.where(flip[:, None, None, None], b.flip(3), b)
        return b, (y_train[idx] if K else None)

    @torch.no_grad()
    def intra_class_diversity(model, n_cls=10, per=16):
        """Mean pairwise ResNet-feature distance within a class: fakes / reals (1 = as diverse as the data)."""
        ratios = []
        sizes = torch.bincount(y_train, minlength=K)
        for k in torch.argsort(sizes, descending=True)[:n_cls].tolist():
            xf = model(torch.randn(per, 64), torch.full((per,), k, dtype=torch.long))
            xr = x_train[by_class[k][torch.randperm(len(by_class[k]))[:per]]]
            ff, fr = torch.from_numpy(features(xf)).float(), torch.from_numpy(features(xr)).float()
            ratios.append((torch.pdist(ff).mean() / torch.pdist(fr).mean()).item())
        return float(np.mean(ratios))

    @torch.no_grad()
    def evaluate(step):
        G_ema.model.eval()
        lab = (lambda m: torch.multinomial(prior, m, replacement=True)) if K else (lambda m: None)
        fakes = torch.cat([G_ema.model(torch.randn(500, 64), lab(500)) for _ in range(args.eval_n // 500)])
        ff = features(fakes)
        fd = frechet(test_feat, ff)
        p, rc = prec_recall(test_feat[:2000], ff[:2000])
        # D diagnostics, no augmentation, raw G (what D actually plays against)
        n = 500
        itr = torch.randperm(len(x_train))[:n]
        d_tr = D(x_train[itr], y_train[itr] if K else None).float()
        d_te = D(x_test[:n], y_test[:n] if K else None).float()
        cf = lab(n)
        d_fk = D(G(torch.randn(n, 64), cf), cf).float()
        rec = dict(step=step, fd=fd, precision=p, recall=rc,
                   d_train_mean=d_tr.mean().item(), d_test_mean=d_te.mean().item(), d_fake_mean=d_fk.mean().item(),
                   d_train_std=d_tr.std().item(), d_fake_std=d_fk.std().item(),
                   overfit_gap=(d_tr.mean() - d_te.mean()).item(),
                   sample_std=fakes.std(0).mean().item())
        if K:
            rec["div_ema"] = intra_class_diversity(G_ema.model)
            rec["div_raw"] = intra_class_diversity(G)
            # decompose D(x, c) = out(phi) + <phi, e_c>/sqrt(d): which term carries the per-sample spread?
            import math as _m
            def parts(x, cc):
                phi = D.features(x).float()
                unc = D.out.float()(phi).squeeze(1)
                proj = (phi * D.cmap(cc).float()).sum(1) / _m.sqrt(D.feat_dim)
                return unc, proj
            ur, pr = parts(x_train[itr], y_train[itr])
            uf, pf = parts(G(torch.randn(n, 64), y_train[itr]), y_train[itr])
            rec.update(unc_std=ur.std().item(), proj_std=pr.std().item(),
                       pair_unc_std=(ur - uf).std().item(), pair_proj_std=(pr - pf).std().item(),
                       pair_proj_mean=(pr - pf).mean().item(),
                       emb_norm=D.cmap.table.weight.norm(dim=1).mean().item(),
                       phi_norm=D.features(x_train[itr]).float().norm(dim=1).mean().item())
        return rec

    t0 = time.time()
    hist = []
    start, resumed = 0, False
    ck = out / "resume.pt"
    if ck.exists():  # resume after an interrupted run (worker restarts kill background jobs)
        st = torch.load(ck, weights_only=False)
        G.load_state_dict(st["G"]); D.load_state_dict(st["D"]); G_ema.model.load_state_dict(st["G_ema"])
        opt_G.load_state_dict(st["opt_G"]); opt_D.load_state_dict(st["opt_D"])
        torch.set_rng_state(st["rng"])
        # resume.pt is written after step N's evaluation and before its training step: redo that training step from
        # the saved random state, skipping the evaluation already logged, as the uninterrupted run continued (the
        # loop used to restart at N + 1: one update fewer, each later step drawing the previous step's random numbers)
        start, t0, resumed = st["step"], time.time() - st["elapsed"], True
        print(f"resumed at step {start} (its training step)", flush=True)
    if args.probe_aug:  # labelled with the loaded checkpoint's step (it was that step + 1)
        probe_aug(D, G_ema.model, sample_real, K, prior if K else None, args, start)
        return
    for step in range(start, args.steps + 1):
        progress = step / args.steps
        if args.transition:
            ts, te = args.transition
            lam = min(max((progress - ts) / max(te - ts, 1e-8), 0.0), 1.0)
            G.cond_scale.fill_(lam)  # a buffer: filled in place, as Task 1 does
            G_ema.model.cond_scale.fill_(lam)
            D.proj_scale = lam
        lr = cosine_interp(*args.lr, progress)
        beta2 = cosine_interp(*args.beta2, progress)
        slot.gamma = log_cosine_interp(*args.gamma, progress)
        critic.p = cosine_interp(*args.aug_p, progress)
        for opt in (opt_G, opt_D):
            set_optimizer_hparams(opt, lr=lr, beta2=beta2)
        if step % args.eval_every == 0 and not (resumed and step == start):
            rec = evaluate(step)
            rec.update({k: float(np.mean([h[k] for h in hist])) for k in hist[0]} if hist else {})
            rec.update(elapsed=time.time() - t0, gamma=slot.gamma, aug_p=critic.p, lr=lr)
            hist = []
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
            if step == args.steps:
                break
            torch.save({"G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.model.state_dict(),
                        "opt_G": opt_G.state_dict(), "opt_D": opt_D.state_dict(), "step": step,
                        "elapsed": time.time() - t0, "rng": torch.get_rng_state()}, ck)
        xr, c = sample_real(args.batch)
        with torch.no_grad():
            xf = G(torch.randn(args.batch, 64), c)
        ds = trainer.d_step({"img": xr}, {"img": xf}, c, step)
        xr, c = sample_real(args.batch)
        zg = torch.randn(args.batch, 64)
        xf = G(zg, c)
        gl, gs = trainer.g_adversarial_loss({"img": xr}, {"img": xf}, c)
        if args.ms_weight > 0:  # mode seeking (Mao et al. 2019): pairs of samples sharing a class, different z
            if args.class_groups >= 2:  # consecutive samples share a class
                a, b, za, zb = xf[0::2], xf[1::2], zg[0::2], zg[1::2]
            else:
                z2 = torch.randn(args.batch, 64)
                a, b, za, zb = xf, G(z2, c), zg, z2
            ratio = (a - b).abs().flatten(1).mean(1) / (za - zb).abs().mean(1)
            gl = gl + args.ms_weight / (ratio.mean() + 1e-5)  # MSGAN form: strong when collapsed, fades otherwise
        opt_G.zero_grad(set_to_none=True)
        gl.backward()
        opt_G.step()
        G_ema.update(G, ema_beta(args.batch, cosine_interp(*args.ema_kimg, progress), (step + 1) * args.batch))
        st = to_floats({**ds, **gs})
        hist.append({k: st[k] for k in ("img/d_loss", "img/g_loss", "img/gap", "img/pair_std", "img/logit_mean")})
    torch.save({"G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.model.state_dict()}, out / "final.pt")


if __name__ == "__main__":
    main()
