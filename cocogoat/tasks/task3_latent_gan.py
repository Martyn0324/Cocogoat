"""Task 3 - class-conditional latent GAN with the data flow  z -> G -> z' -> Decoder -> fake -> D.

Stage ``vae``: beta-VAE on the Task 1 image dataset (same trainer as Task 2); its encoder stays frozen from here on.
Stage ``gan``: latent generator + two critics, all with RpGAN + R1 + R2, and by default a fine-tuned decoder
(the user's decision, 2 January 2027; postmortem, Task 3 root cause 2 (g), E3):
  * image critic on images: fakes Dec(z') vs the training images themselves (img_real "pixels", mirrored like
    their latents). The decoder trains with the generator (dec_ft; encoder frozen): its adversarial gradient from
    the generator's samples is rescaled at its last layer to dec_adv x a reconstruction anchor's (L1 + LPIPS on
    posterior samples of training images outside the VAE holdout), plus the anchor's own gradient. The decoder the
    generator trained with is saved in every checkpoint and export ("decoder"): decode with it, not with vae.pt's.
    With a frozen decoder a real-pixel critic wins on the decoder's blur, which the generator cannot fix (E3, F2);
    the frozen-decoder design is img_real "decoded", dec_ft False: fakes Dec(z') vs *decoded reals* Dec(z_real),
    so the critic cannot win on blur (bit-for-bit the stage before 2 January).
  * latent critic on z' vs posterior samples of real images: keeps z' on the decoder's training
    manifold (the old failure mode: off-manifold latents that decode to look-alike images).
  * optional OT penalty lambda * ||z' - z||^2 on the generator.

Metrics: FID/KID/precision/recall of Dec(G(z)) against the *real* images (directly comparable with
Task 1), plus against decoded reals, plus the VAE's rFID (the floor any latent model inherits).

Usage (Colab):
    python -m cocogoat.tasks.task3_latent_gan --dataset genshin
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from cocogoat.data import diff_augment
from cocogoat.data.video import ClipBank
from cocogoat.metrics import ImageEvaluator
from cocogoat.models.gan2d import Discriminator, DiscriminatorConfig
from cocogoat.models.latent_gan import LatentGenerator, LatentGeneratorConfig
from cocogoat.models.vae import VAEConfig, load_vae
from cocogoat.metrics.artifacts import seam_ratio
from cocogoat.metrics.video import psnr
from cocogoat.nn import count_params
from cocogoat.tasks.common import (
    DRIVE_ROOT,
    fresh_smoke_run,
    USER_DATA,
    apply_overrides,
    make_feature_fn,
    parse_override,
    load_compatible,
    resume_or_skip,
    rotate_old_error,
    sample_labels,
    summarize_metrics_md,
)
from cocogoat.tasks.task1_gan64 import PixelCritic, Task1Config, load_data
from cocogoat.tasks.task2_world import Task2Config, train_vae
from cocogoat.train import (
    EMA,
    Every,
    RunDir,
    TrainClock,
    autocast,
    cosine_interp,
    describe_env,
    ema_beta,
    log_cosine_interp,
    rng_state,
    save_grid,
    seed_everything,
    set_optimizer_hparams,
    set_rng_state,
    setup_torch,
)
from cocogoat.train.adversarial import AdversarialTrainer, Critic, CriticSlot, make_adam, maybe_compile, to_floats


def _vae_stage_defaults() -> Task2Config:
    c = Task2Config()
    c.vae_hours = 1.0
    # Resize up-sampling: no latent-cell seams, and sharper at equal steps on the 64 px bench (postmortem, Task 5
    # review, "Image quality" item 1). VAEConfig's default stays "subpixel" for checkpoints saved without the field.
    c.vae = VAEConfig(up="resize")
    # Half-side random crops; evaluation, samples and latent statistics still use whole images. Over the schedule a
    # step costs ~3x fewer FLOPs (vae_cost.py --task 3: 7.0 / 13.8 vs 28.2 / 38.0 GFLOPs per image before / after
    # the critic starts), so the budget buys ~3x more steps. On an f8 bench VAE (this latent shape) crops were
    # sharper than whole images at equal compute (postmortem/evidence.md, "f8 VAE: up-sampler and crop A/B").
    c.vae_crop = 32
    return c


@dataclass
class Task3Config:
    run_dir: str = str(DRIVE_ROOT / "runs" / "task3")
    dataset: str = "genshin"
    data_path: str = str(USER_DATA / "Complete_dataset.npy")
    labels: str = "auto"
    num_clusters: int = 100
    resolution: int = 64
    holdout: int = 2000
    stage: str = "all"                       # vae | gan | all
    vae_stage: Task2Config = field(default_factory=_vae_stage_defaults)
    G: LatentGeneratorConfig = field(default_factory=LatentGeneratorConfig)
    D_img: DiscriminatorConfig = field(default_factory=DiscriminatorConfig)
    D_lat: DiscriminatorConfig = field(default_factory=lambda: DiscriminatorConfig(
        resolution=8, in_channels=16, channels={8: 512, 4: 512}, blocks=3, attn_res=(8,), heads=8))
    batch: int = 256
    hours: float = 3.0
    max_steps: int = 0
    lr: tuple = (2e-4, 5e-5)
    beta2: tuple = (0.9, 0.99)
    gamma_img: tuple = (2.0, 2.0)           # held: the image critic diverged once a decaying gamma fell below ~0.4
    gamma_lat: tuple = (1.0, 1.0)
    lat_weight: float = 1.0                  # generator weight of the latent critic
    ot_weight: tuple = (0.1, 0.01)           # OT penalty schedule (0 disables)
    # Decoder fine-tuning (module docstring; on by default since 2 January 2027, the user's decision). img_real: the
    # image critic's reals, "pixels" (the images themselves, mirrored like their latents) or "decoded" (Dec of
    # posterior samples). dec_ft needs "pixels". dec_adv: the decoder's adversarial / anchor gradient-norm ratio at
    # its last layer, one value (constant) or two (cosine from the first at the start to the second at the end of
    # the budget). dec_lr, AdamW betas (0.5, 0.9) and dec_lpips: the VAE's. img_real "decoded" with dec_ft False is
    # the frozen-decoder stage of before.
    img_real: str = "pixels"
    dec_ft: bool = True
    dec_adv: tuple = (0.1,)
    dec_lr: float = 2e-5
    dec_lpips: float = 1.0
    ema_kimg: tuple = (10.0, 300.0)
    aug_p: tuple = (0.2, 0.6)
    aug_policy: str = "color,translation,cutout"
    lat_aug_policy: str = "translation"
    reg_every: int = 8
    reg_fp32: bool = False
    amp: bool = True
    compile: bool = True
    log_every: int = 100
    sample_minutes: float = 15.0
    eval_minutes: float = 45.0
    ckpt_minutes: float = 20.0
    eval_n: int = 10000
    final_eval_n: int = 50000
    metrics: str = "inception"
    seed: int = 0
    device: str | None = None
    smoke: bool = False
    force: bool = False


def smoke_config(cfg: Task3Config) -> Task3Config:
    from cocogoat.tasks import task2_world

    cfg.smoke = True
    cfg.vae_stage = task2_world.smoke_config(Task2Config())
    cfg.vae_stage.max_steps = 4
    cfg.vae_stage.vae.up = _vae_stage_defaults().vae.up  # the full run's up-sampler
    cfg.vae_stage.vae_crop = _vae_stage_defaults().vae_crop  # and its crops (32 of 64 px)
    cfg.G = LatentGeneratorConfig(z_global_dim=8, w_dim=16, cond_dim=8, width=32, depth=2, heads=2, expansion=2.0)
    cfg.D_img = DiscriminatorConfig(channels={64: 16, 32: 16, 16: 24, 8: 32, 4: 32}, blocks=1, expansion=2.0, heads=2)
    cfg.D_lat = DiscriminatorConfig(resolution=8, in_channels=16, channels={8: 32, 4: 32}, blocks=1, attn_res=(8,),
                                    heads=2, expansion=2.0)
    cfg.batch, cfg.max_steps, cfg.holdout = 8, 6, 16
    cfg.log_every = 2
    cfg.sample_minutes = cfg.eval_minutes = cfg.ckpt_minutes = 0.0
    cfg.eval_n = cfg.final_eval_n = 64
    cfg.metrics = "random"
    cfg.amp = False
    cfg.compile = False
    return cfg


def vae_floor_metrics(ev_real: ImageEvaluator, ev_decoded: ImageEvaluator) -> dict:
    """FID/KID/precision/recall of decoded reals (the decoder's ceiling) against the reals, scored on the decoded
    evaluator's feature subsample, i.e. at the same sample size as a periodic evaluation (FID is biased upward
    at small n, so the floor must be measured at the n the generator is measured at)."""
    m = ev_real.score_features(ev_decoded.real_sub)
    return {f"vae_floor_{k}": m[k] for k in ("fid", "kid_x1000", "precision", "recall", "n_fake")}


def dec_adv_at(values, progress: float) -> float:
    """The decoder's adversarial / anchor ratio at ``progress`` (0 at the start, 1 at the end of the budget): one value
    is a constant; two values (start, end) follow a cosine from start to end."""
    if len(values) not in (1, 2) or min(values) < 0:
        raise ValueError(f"dec_adv takes one or two values >= 0 (a constant, or a cosine from start to end); "
                         f"got {values!r}")
    return float(values[0]) if len(values) == 1 else cosine_interp(values[0], values[1], progress)


def balance_decoder_gradients(decoder: torch.nn.Module, last: torch.Tensor, rec: torch.Tensor, ratio: float):
    """Rescale the adversarial gradient already in the decoder's .grad so that its norm at ``last`` (the decoder's last
    layer) is ``ratio`` x the anchor loss ``rec``'s there, then add the anchor's own gradient: the VQGAN adaptive
    weight (as task2_world.adaptive_weight, same 1e-4 and clamp). Returns the scale given to the adversarial part
    (a 0-dim tensor: no device sync)."""
    g_rec = torch.autograd.grad(rec, last, retain_graph=True)[0].norm()
    g_adv = last.grad.norm() if last.grad is not None else torch.zeros_like(g_rec)
    scale = ratio * (g_rec / (g_adv + 1e-4)).clamp(0.0, 1e4)
    for p in decoder.parameters():
        if p.grad is not None:
            p.grad.mul_(scale)
    rec.backward()
    return scale


def real_images(bank: torch.Tensor, idx: torch.Tensor, n_orig: int) -> torch.Tensor:
    """Images in [-1, 1] for latent-bank indices: the bank holds [originals; their mirror images], so index
    n_orig + i is image i mirrored left-right."""
    x = bank[idx % n_orig].float() / 127.5 - 1
    return torch.where((idx >= n_orig)[:, None, None, None], x.flip(3), x)


def check_decoder_options(cfg: Task3Config) -> None:
    if cfg.img_real not in ("decoded", "pixels"):
        raise ValueError(f"img_real must be 'decoded' or 'pixels', got {cfg.img_real!r}")
    if cfg.dec_ft and cfg.img_real != "pixels":
        raise ValueError("dec_ft needs img_real 'pixels': with decoded reals the image critic compares the decoder "
                         "with itself, and its gradient cannot pull the decoder toward the real images")
    dec_adv_at(cfg.dec_adv, 0.0)


class LatentCritic(Critic):
    keys = ("lat",)

    def __init__(self, D: Discriminator, policy: str, p: float):
        super().__init__()
        self.D = D
        self.policy = policy
        self.p = p
        object.__setattr__(self, "D_fast", None)

    def set_fast(self, module) -> None:
        object.__setattr__(self, "D_fast", module)

    def encode(self, sample):
        return {"lat": diff_augment(sample["lat"], self.policy, self.p)}

    def head(self, enc, cond):
        net = self.D_fast if (self.fast and self.D_fast is not None) else self.D
        return net(enc["lat"], cond)


def run(cfg: Task3Config) -> dict:
    check_decoder_options(cfg)  # before any stage runs
    device = setup_torch(cfg.device)
    seed_everything(cfg.seed)
    root = Path(cfg.run_dir)
    for sub in ("", "vae", "gan"):
        (root / sub).mkdir(parents=True, exist_ok=True)
        rotate_old_error(root / sub)
    rd_root = RunDir(root, config=cfg)
    with rd_root.capture_errors():
        rd_root.print(f"env: {describe_env()}")
        # ---- data (same images / labels as Task 1) ----
        t1 = Task1Config(dataset=cfg.dataset, data_path=cfg.data_path, labels=cfg.labels,
                         num_clusters=cfg.num_clusters, resolution=cfg.resolution, metrics=cfg.metrics)
        images, labels, num_classes, label_source = load_data(t1, rd_root, device)
        n = len(images)
        perm = np.random.default_rng(0).permutation(n)
        hold = perm[:cfg.holdout]
        train_idx = perm[cfg.holdout:]
        train_bank = ClipBank(images[train_idx], np.arange(len(train_idx)), device)
        test_bank = ClipBank(images[hold], np.arange(len(hold)), device)
        rd_root.print(f"data {images.shape}, classes={num_classes} ({label_source}); VAE holdout {len(hold)}")

        # ---- stage A: VAE ----
        vcfg = cfg.vae_stage
        vcfg.resolution, vcfg.metrics, vcfg.amp, vcfg.force = cfg.resolution, cfg.metrics, cfg.amp, cfg.force
        vae_path = root / "vae" / "vae.pt"
        if cfg.stage in ("vae", "all"):
            vae_path = train_vae(vcfg, train_bank, test_bank, device, root / "vae")
        if cfg.stage == "vae":
            return {}
        out = train_latent_gan(cfg, vae_path, images, labels, num_classes, label_source, device, root / "gan",
                               holdout=hold)
        rd_root.print("task 3 finished")
        return out


def train_latent_gan(cfg: Task3Config, vae_path: Path, images: np.ndarray, labels: np.ndarray | None,
                     num_classes: int, label_source: str, device: torch.device, run_dir: Path,
                     holdout: np.ndarray | None = None) -> dict:
    """holdout: indices of the VAE's held-out images. A fine-tuned decoder never trains to reconstruct them, and its
    reconstructions of them are scored at each evaluation (rec_fid, rec_psnr; vae.pt's decoder: rec_*_start). Each
    evaluation with a fine-tuned decoder also scores the same generated latents decoded by vae.pt's decoder (dec0_*)."""
    check_decoder_options(cfg)
    rd = RunDir(run_dir, config=cfg)
    with rd.capture_errors():
        if resume_or_skip(rd, cfg.hours, cfg.force):
            return {}
        vae = load_vae(str(vae_path), device).requires_grad_(False).eval()
        lc, ls = vae.cfg.latent_channels, cfg.resolution // vae.cfg.downsample

        # ---- encode the whole dataset once: posterior mean + logvar (normalised space) ----
        # x-flip augmentation happens in PIXEL space (each image is encoded as-is and mirrored): the decoder is
        # not flip-equivariant, so mirroring a latent grid moves each cell without mirroring its content and
        # decodes to seams at every cell column (vertical stripes), which the critics would learn as "real".
        imgs_t = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2)  # uint8 on CPU
        n_orig = len(imgs_t)
        means, logstds = [], []
        with torch.no_grad():
            for mirror in (False, True):
                for i in range(0, n_orig, 1024):
                    x = imgs_t[i:i + 1024].to(device).float() / 127.5 - 1
                    if mirror:
                        x = x.flip(3)
                    with autocast(device, cfg.amp):
                        m, lv = vae.encode(x)
                    means.append(vae.normalize(m.float()).half())
                    logstds.append((0.5 * lv.float() - vae.latent_std.log().view(1, -1, 1, 1)).half())
        lat_mean = torch.cat(means)        # [originals; mirrored originals]
        lat_logstd = torch.cat(logstds)
        y_all = torch.from_numpy(labels).to(device).repeat(2) if labels is not None else None
        rd.print(f"encoded {n_orig} images (+ their mirror images) -> latents {tuple(lat_mean.shape[1:])}; "
                 f"mean posterior std (normalised units) {lat_logstd.float().exp().mean():.3f}")
        img_bank = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous().to(device)
        hold_t = torch.as_tensor(np.asarray(holdout if holdout is not None else [], dtype=np.int64), device=device)
        pixels = cfg.img_real == "pixels"

        def posterior(idx):
            eps = torch.randn(len(idx), lc, ls, ls, device=device)
            return lat_mean[idx].float() + eps * lat_logstd[idx].float().exp()

        def sample_real(b: int):
            idx = torch.randint(len(lat_mean), (b,), device=device)
            return posterior(idx), (y_all[idx] if y_all is not None else None), idx

        cfg.G.latent_channels, cfg.G.latent_size, cfg.G.num_classes = lc, ls, num_classes
        cfg.D_img.resolution, cfg.D_img.num_classes = cfg.resolution, num_classes
        cfg.D_lat.resolution, cfg.D_lat.in_channels, cfg.D_lat.num_classes = ls, lc, num_classes
        G = LatentGenerator(cfg.G).to(device)
        D_img = Discriminator(cfg.D_img).to(device)
        D_lat = Discriminator(cfg.D_lat).to(device)
        G_ema = EMA(G)
        rd.print(f"G {count_params(G) / 1e6:.2f}M, D_img {count_params(D_img) / 1e6:.2f}M, "
                 f"D_lat {count_params(D_lat) / 1e6:.2f}M params")
        opt_G = make_adam(G.parameters(), cfg.lr[0], cfg.beta2[0])
        opt_Di = make_adam(D_img.parameters(), cfg.lr[0], cfg.beta2[0])
        opt_Dl = make_adam(D_lat.parameters(), cfg.lr[0], cfg.beta2[0])
        opt_dec, lpips, anchor_pool = None, None, None
        if cfg.dec_ft:
            from cocogoat.losses.perceptual import PerceptualLoss

            vae.decoder.requires_grad_(True)
            opt_dec = torch.optim.AdamW(vae.decoder.parameters(), lr=cfg.dec_lr, betas=(0.5, 0.9), weight_decay=0.0)
            lpips = PerceptualLoss(device, random_weights=cfg.metrics == "random")
            keep = torch.ones(n_orig, dtype=torch.bool, device=device)
            keep[hold_t] = False
            anchor_pool = torch.cat([keep.nonzero().flatten(), keep.nonzero().flatten() + n_orig])  # + mirror images
        crit_img = PixelCritic(D_img, cfg.aug_policy, cfg.aug_p[0])
        crit_lat = LatentCritic(D_lat, cfg.lat_aug_policy, cfg.aug_p[0])
        slot_img = CriticSlot("img", crit_img, opt_Di, g_weight=1.0, gamma=cfg.gamma_img[0])
        slot_lat = CriticSlot("lat", crit_lat, opt_Dl, g_weight=cfg.lat_weight, gamma=cfg.gamma_lat[0])
        trainer = AdversarialTrainer([slot_img, slot_lat], device, amp=cfg.amp, reg_every=cfg.reg_every,
                                     reg_fp32=cfg.reg_fp32)
        G_fast = maybe_compile(G, cfg.compile)
        crit_img.set_fast(maybe_compile(D_img, cfg.compile))
        crit_lat.set_fast(maybe_compile(D_lat, cfg.compile))
        compiled = G_fast is not None

        step, nimg, best_fid, elapsed = 0, 0, float("inf"), 0.0
        st = rd.load_checkpoint()
        # vae.pt's decoder stays the reference of the decoded reals, the VAE floor and rec_*_start whenever the decoder
        # in use may differ from it
        vae0 = copy.deepcopy(vae).requires_grad_(False) if cfg.dec_ft or (st and "decoder" in st) else vae
        modules = {"G": G, "D_img": D_img, "D_lat": D_lat, "G_ema": G_ema, "opt_G": opt_G, "opt_Di": opt_Di,
                   "opt_Dl": opt_Dl}
        if st and "decoder" in st:  # the decoder this generator trained with, even if dec_ft is now off
            modules["decoder"] = vae.decoder
            if opt_dec is not None and "opt_dec" in st:
                modules["opt_dec"] = opt_dec
        resumed = load_compatible(rd, modules, st)
        if resumed:
            step, nimg, best_fid, elapsed = st["step"], st["nimg"], st["best_fid"], st["elapsed"]
            set_rng_state(st["rng"])
            rd.print(f"resumed latent GAN at step {step}"
                     + (" with the fine-tuned decoder it trained with" if "decoder" in modules else ""))
        tuned = cfg.dec_ft or (resumed and "decoder" in modules)  # the decoder in use may differ from vae.pt's
        if not tuned:
            vae0 = vae

        def decoder_state() -> dict:
            return {"decoder": vae.decoder.state_dict()} if tuned else {}

        prior = None
        if y_all is not None:
            prior = torch.bincount(y_all, minlength=num_classes).float()
            prior = prior / prior.sum()
        gen = torch.Generator(device=device).manual_seed(1234)
        fixed_z = torch.randn(64, lc, ls, ls, device=device, generator=gen)
        fixed_zg = torch.randn(64, cfg.G.z_global_dim, device=device, generator=gen)
        if num_classes:
            top = torch.argsort(torch.bincount(y_all, minlength=num_classes), descending=True)[:8]
            fixed_c = top[torch.arange(8, device=device) % len(top)].repeat_interleave(8)
        else:
            fixed_c = None

        def decode(z):
            return vae.decode_normalized(z)

        def generate(model, b, c=None, z=None, zg=None):
            z = torch.randn(b, lc, ls, ls, device=device) if z is None else z
            zg = torch.randn(b, cfg.G.z_global_dim, device=device) if zg is None else zg
            return model(z, zg, c), z

        feature_fn = make_feature_fn(cfg.metrics, device)
        evaluator = {}

        def get_evaluator(kind: str):
            if kind not in evaluator:
                if kind == "real":
                    batches = (img_bank[i:i + 500].float() / 127.5 - 1 for i in range(0, len(img_bank), 500))
                elif kind == "holdout":  # the VAE's held-out images (reconstruction targets of rec_metrics only)
                    batches = (img_bank[hold_t[i:i + 500]].float() / 127.5 - 1 for i in range(0, len(hold_t), 500))
                else:  # decoded reals (posterior means), by vae.pt's decoder
                    def _dec():
                        for i in range(0, n_orig, 500):
                            with torch.no_grad(), autocast(device, cfg.amp):
                                yield vae0.decode_normalized(lat_mean[i:i + 500].float()).float().clamp(-1, 1)
                    batches = _dec()
                cache = None if kind == "holdout" else rd.path / f"stats_{kind}_{cfg.metrics}.npz"
                evaluator[kind] = ImageEvaluator(feature_fn, batches, cache=cache)
            return evaluator[kind]

        @torch.no_grad()
        def rec_metrics(model) -> dict:
            """A decoder's reconstructions (posterior means) of the VAE's held-out images: FID vs the images, PSNR."""
            ev, feats, ps = get_evaluator("holdout"), [], []
            for i in range(0, len(hold_t), 500):
                j = hold_t[i:i + 500]
                with autocast(device, cfg.amp):
                    r = model.decode_normalized(lat_mean[j].float()).float().clamp(-1, 1)
                ps.append(psnr(r, img_bank[j].float() / 127.5 - 1))
                feats.append(ev.feature_fn(r).cpu().numpy())
            feats = np.concatenate(feats)
            return {"rec_fid": ev.score_features(feats, kid_subset=min(1000, len(feats)))["fid"],
                    "rec_psnr": float(torch.cat(ps).mean())}

        @torch.no_grad()
        def sample_fn(b: int, both: bool = False):
            """b samples decoded by the decoder in use; with both, also the same latents decoded by vae.pt's."""
            c = sample_labels(prior, b, device)
            with autocast(device, cfg.amp):
                z_fake, _ = generate(G_ema.model, b, c)
                x = decode(z_fake).float().clamp(-1, 1)
                return (x, vae0.decode_normalized(z_fake).float().clamp(-1, 1)) if both else x

        def sample_features(ev: ImageEvaluator, n: int, batch: int = 500):
            """Features of n samples (in ev.features_of's batches: the same draws) and, while the decoder in use is not
            vae.pt's, of the same latents decoded by vae.pt's decoder (else None)."""
            if not tuned:
                return ev.features_of(sample_fn, n, batch), None
            f, f0 = [], []
            for i in range(0, n, batch):
                x, x0 = sample_fn(min(batch, n - i), both=True)
                f.append(ev.feature_fn(x).cpu().numpy())
                f0.append(ev.feature_fn(x0).cpu().numpy())
            return np.concatenate(f), np.concatenate(f0)

        def evaluate(n: int, tag: str, track_best: bool = True) -> dict:
            nonlocal best_fid
            t0 = time.time()
            ev = get_evaluator("real")
            feats, feats0 = sample_features(ev, n)
            m = ev.score_features(feats)
            m_dec = get_evaluator("decoded").score_features(feats)
            m.update({f"vs_decoded_{k}": v for k, v in m_dec.items() if k in ("fid", "kid_x1000", "precision", "recall")})
            if feats0 is not None:  # the same generated latents through vae.pt's decoder (the bench's decoder swap)
                m0 = ev.score_features(feats0)
                m.update({f"dec0_{k}": m0[k] for k in ("fid", "kid_x1000", "precision", "recall")})
            if "floor" not in evaluator:  # decoded reals vs reals, once (same features every time)
                evaluator["floor"] = vae_floor_metrics(ev, get_evaluator("decoded"))
            m.update(evaluator["floor"])
            if tuned and len(hold_t):
                if "rec_start" not in evaluator:  # vae.pt's decoder, once
                    evaluator["rec_start"] = {f"{k}_start": v for k, v in rec_metrics(vae0).items()}
                m.update(rec_metrics(vae))
                m.update(evaluator["rec_start"])
            m.update(seam_ratio(sample_fn(512), vae.cfg.downsample))  # latent-cell seams of the fakes (1.0 = none)
            m.update(step=step, kimg=nimg / 1000, hours=clock.now() / 3600, eval_seconds=time.time() - t0, tag=tag)
            rd.log_metrics(kind="eval", **m)
            rd.print(f"[eval {tag}] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                 for k, v in m.items()))
            if track_best and m["fid"] < best_fid:
                best_fid = m["fid"]
                torch.save({"G_ema": G_ema.state_dict(), "config": dataclasses.asdict(cfg), "metrics": m,
                            **decoder_state()}, rd.path / "ckpt" / "best_G_ema.pt")
            return m

        def finalize_best() -> dict | None:
            """Full evaluation of the best periodic checkpoint; exports G_ema_best.pt and its sample grids."""
            best_path = rd.path / "ckpt" / "best_G_ema.pt"
            if not best_path.exists():
                return None
            best = torch.load(best_path, map_location="cpu", weights_only=False)
            current = {k: v.clone() for k, v in G_ema.state_dict().items()}
            current_dec = {k: v.clone() for k, v in vae.decoder.state_dict().items()} if "decoder" in best else None
            G_ema.load_state_dict(best["G_ema"])
            if current_dec is not None:  # evaluate and export the best generator with its own decoder
                vae.decoder.load_state_dict(best["decoder"])
            m = evaluate(cfg.final_eval_n, "best", track_best=False)
            m["periodic_fid"] = best["metrics"].get("fid")
            m.update({k: best["metrics"][k] for k in ("step", "kimg", "hours") if k in best["metrics"]})
            torch.save({"G_ema": best["G_ema"], "config": dataclasses.asdict(cfg), "num_classes": num_classes,
                        "label_source": label_source, "vae_path": str(vae_path), "metrics": m,
                        **({"decoder": best["decoder"]} if current_dec is not None else {})},
                       rd.path / "G_ema_best.pt")
            with torch.no_grad(), autocast(device, cfg.amp):
                save_grid(decode(G_ema.model(fixed_z, fixed_zg, fixed_c)).float().clamp(-1, 1),
                          rd.path / "samples" / "best.png")
                if num_classes:
                    cls = torch.randperm(num_classes, device=device)[:16].repeat_interleave(8)
                    zz, _ = generate(G_ema.model, len(cls), cls)
                    save_grid(decode(zz).float().clamp(-1, 1), rd.path / "samples" / "best_per_class.png", nrow=8)
            G_ema.load_state_dict(current)
            if current_dec is not None:
                vae.decoder.load_state_dict(current_dec)
            return m

        def checkpoint():
            rd.save_checkpoint({"G": G.state_dict(), "D_img": D_img.state_dict(), "D_lat": D_lat.state_dict(),
                                "G_ema": G_ema.state_dict(), "opt_G": opt_G.state_dict(), "opt_Di": opt_Di.state_dict(),
                                "opt_Dl": opt_Dl.state_dict(), "step": step, "nimg": nimg, "best_fid": best_fid,
                                "elapsed": clock.now(), "rng": rng_state(), **decoder_state(),
                                **({"opt_dec": opt_dec.state_dict()} if opt_dec is not None else {})})

        with torch.no_grad(), autocast(device, cfg.amp):
            zr = sample_real(64)[0]
            save_grid(decode(zr).float().clamp(-1, 1), rd.path / "samples" / "decoded_real.png")
            seams_real = seam_ratio(decode(sample_real(512)[0]).float(), vae.cfg.downsample)
        rd.print(f"latent-cell seams of decoded reals (1.0 = none): vertical {seams_real['seam_v']:.2f}, "
                 f"horizontal {seams_real['seam_h']:.2f}")
        save_grid(img_bank[:64].float() / 127.5 - 1, rd.path / "samples" / "real.png")

        def decoder_step(ratio: float) -> dict:
            """The decoder's adversarial gradient (already in .grad, from the generator's samples) rescaled to ratio x
            the anchor's at its last layer, plus the anchor's: L1 + LPIPS on posterior samples of training images."""
            idx = anchor_pool[torch.randint(len(anchor_pool), (cfg.batch,), device=device)]
            z, x = posterior(idx), real_images(img_bank, idx, n_orig)
            with autocast(device, cfg.amp):
                x_rec = decode(z).float()
            rec = (x_rec - x).abs().mean() + cfg.dec_lpips * lpips(x_rec, x)
            w = balance_decoder_gradients(vae.decoder, vae.decoder.out.weight, rec, ratio)
            torch.nn.utils.clip_grad_norm_(vae.decoder.parameters(), 1.0)
            opt_dec.step()
            return {"dec_rec": rec.detach(), "dec_w": w, "dec_adv": ratio}

        def train_step(g_net, ot_w, dec_ratio):
            # ---- critics ----
            z_real, c, idx = sample_real(cfg.batch)
            with torch.no_grad(), autocast(device, cfg.amp):
                x_real = real_images(img_bank, idx, n_orig) if pixels else decode(z_real).float()
                z_fake, _ = generate(g_net, cfg.batch, c)
                x_fake = decode(z_fake).float()
            d_stats = trainer.d_step({"img": x_real, "lat": z_real}, {"img": x_fake, "lat": z_fake.float()}, c, step)
            # ---- generator ----
            z_real, c, idx = sample_real(cfg.batch)
            with torch.no_grad(), autocast(device, cfg.amp):
                x_real = real_images(img_bank, idx, n_orig) if pixels else decode(z_real).float()
            with autocast(device, cfg.amp):
                z_fake, z_in = generate(g_net, cfg.batch, c)
                x_fake = decode(z_fake)
            adv, g_stats = trainer.g_adversarial_loss({"img": x_real, "lat": z_real},
                                                      {"img": x_fake.float(), "lat": z_fake.float()}, c)
            ot = (z_fake.float() - z_in).square().mean()
            loss = adv + ot_w * ot
            opt_G.zero_grad(set_to_none=True)
            if opt_dec is not None:
                opt_dec.zero_grad(set_to_none=True)
            loss.backward()
            opt_G.step()
            dec_stats = decoder_step(dec_ratio) if opt_dec is not None else {}
            return d_stats, g_stats, dec_stats, z_fake.detach(), z_real, ot.detach()

        budget = cfg.hours * 3600
        clock = TrainClock(elapsed)
        sample_timer, eval_timer, ckpt_timer = Every(cfg.sample_minutes * 60), Every(cfg.eval_minutes * 60), \
            Every(cfg.ckpt_minutes * 60)
        t_log, n_log = time.time(), 0
        clock.start()
        while True:
            progress = clock.now() / budget
            if (cfg.max_steps and step >= cfg.max_steps) or (not cfg.max_steps and progress >= 1.0):
                break
            lr = cosine_interp(*cfg.lr, progress)
            beta2 = cosine_interp(*cfg.beta2, progress)
            slot_img.gamma = log_cosine_interp(*cfg.gamma_img, progress)
            slot_lat.gamma = log_cosine_interp(*cfg.gamma_lat, progress)
            crit_img.p = crit_lat.p = cosine_interp(*cfg.aug_p, progress)
            ot_w = log_cosine_interp(*cfg.ot_weight, progress) if max(cfg.ot_weight) > 0 else 0.0
            dec_ratio = dec_adv_at(cfg.dec_adv, progress)
            for opt in (opt_G, opt_Di, opt_Dl):
                set_optimizer_hparams(opt, lr=lr, beta2=beta2)

            try:
                d_stats, g_stats, dec_stats, z_fake, z_real, ot = train_step(G_fast if G_fast is not None else G, ot_w,
                                                                             dec_ratio)
            except Exception as exc:  # noqa: BLE001
                if compiled and step < 5:
                    rd.print(f"torch.compile failed ({type(exc).__name__}: {str(exc)[:300]}); using eager mode")
                    torch._dynamo.reset()
                    G_fast, compiled = None, False
                    crit_img.set_fast(None)
                    crit_lat.set_fast(None)
                    continue
                raise
            nimg += cfg.batch
            step += 1
            G_ema.update(G, ema_beta(cfg.batch, cosine_interp(*cfg.ema_kimg, progress), nimg))
            n_log += 1

            if step % cfg.log_every == 0:
                dt = time.time() - t_log
                with torch.no_grad():
                    zf = z_fake.detach().float()
                    lat_stats = {"fake_lat_mean": float(zf.mean()), "fake_lat_std": float(zf.std()),
                                 "real_lat_std": float(z_real.std()),
                                 "fake_batch_div": float(torch.pdist(zf.flatten(1)[:64]).mean()),
                                 "real_batch_div": float(torch.pdist(z_real.flatten(1)[:64]).mean())}
                stats = {**to_floats(d_stats), **to_floats(g_stats), **to_floats(dec_stats), **lat_stats,
                         "ot": float(ot), "ot_w": ot_w, "lr": lr,
                         "gamma_img": slot_img.gamma, "gamma_lat": slot_lat.gamma, "aug_p": crit_img.p,
                         "it_per_s": n_log / max(dt, 1e-9)}
                rd.log_metrics(kind="train", step=step, kimg=nimg / 1000, hours=clock.now() / 3600, **stats)
                rd.write_status(step=step, kimg=nimg / 1000, hours=clock.now() / 3600, budget_hours=cfg.hours,
                                progress=progress, best_fid=best_fid, **stats)
                if step % (cfg.log_every * 10) == 0 or cfg.max_steps:
                    rd.print(f"step {step} " + " ".join(f"{k}={v:.4g}" for k, v in stats.items()))
                t_log, n_log = time.time(), 0
            if sample_timer() or (cfg.max_steps and step == cfg.max_steps):
                clock.pause()
                with torch.no_grad(), autocast(device, cfg.amp):
                    grid = decode(G_ema.model(fixed_z, fixed_zg, fixed_c)).float().clamp(-1, 1)
                save_grid(grid, rd.path / "samples" / f"step{step:07d}.png")
                save_grid(grid, rd.path / "samples" / "latest.png")
                clock.start()
            if eval_timer():
                clock.pause()
                evaluate(cfg.eval_n, "periodic")
                clock.start()
            if ckpt_timer():
                clock.pause()
                checkpoint()
                clock.start()
        clock.pause()
        checkpoint()
        # The final evaluation does not compete for "best" (more samples than the periodic ones, and FID falls with
        # the sample count); the best periodic checkpoint gets its own full evaluation and export.
        final = evaluate(cfg.final_eval_n, "final", track_best=False)
        best_m = finalize_best()
        with torch.no_grad(), autocast(device, cfg.amp):
            save_grid(decode(G_ema.model(fixed_z, fixed_zg, fixed_c)).float().clamp(-1, 1),
                      rd.path / "samples" / "final.png")
            if num_classes:
                cls = torch.randperm(num_classes, device=device)[:16].repeat_interleave(8)
                zz, _ = generate(G_ema.model, len(cls), cls)
                save_grid(decode(zz).float().clamp(-1, 1), rd.path / "samples" / "final_per_class.png", nrow=8)
        torch.save({"G_ema": G_ema.state_dict(), "config": dataclasses.asdict(cfg), "num_classes": num_classes,
                    "label_source": label_source, "vae_path": str(vae_path), **decoder_state()},
                   rd.path / "G_ema_final.pt")
        vae_metrics = {}
        vm = run_dir.parent / "vae" / "vae_metrics.json"
        if vm.exists():
            import json

            vae_metrics = json.loads(vm.read_text())
        summary = {"final": final, "best": best_m,
                   "vae": {k: vae_metrics.get(k) for k in ("psnr", "ssim", "lpips", "rfid", "seam_v", "seam_h")},
                   "decoded_real_seams": seams_real,
                   "steps": step, "kimg": nimg / 1000, "hours": clock.now() / 3600, "num_classes": num_classes,
                   "label_source": label_source, "budget_hours": cfg.hours, "decoder_fine_tuned": tuned}
        rd.write_json("final_metrics.json", summary)
        (rd.path / "report.md").write_text(summarize_metrics_md(
            "Task 3 - latent GAN final metrics",
            {**{k: v for k, v in final.items() if not isinstance(v, str)},
             **({f"best_{k}": v for k, v in best_m.items() if not isinstance(v, str)} if best_m else {}),
             **{f"vae_{k}": v for k, v in summary["vae"].items() if v is not None}},
            ["fid/kid/precision/recall: Dec(G(z)) vs real images; vs_decoded_*: vs VAE reconstructions; "
             "vae_rfid: reconstruction floor.",
             "seam_v / seam_h: jump across latent-cell edges / jump elsewhere (vertical / horizontal seams; "
             f"1.0 = none). Decoded reals: {seams_real['seam_v']:.2f} / {seams_real['seam_h']:.2f}.",
             "Final model: samples/final.png, samples/final_per_class.png; weights: G_ema_final.pt",
             "Best periodic checkpoint (re-evaluated on the final sample count): samples/best.png, "
             "samples/best_per_class.png; weights: G_ema_best.pt"]
            + (["Fine-tuned decoder: G_ema_final.pt and G_ema_best.pt carry the decoder each generator trained with "
                "('decoder'); fid and the samples use it. dec0_*: the same generated latents decoded by vae.pt's "
                "decoder instead (fid / dec0_fid above 1: the tuned decoder renders them worse; FD ratio 1.15-1.20 "
                "on the post-mortem's CPU bench). rec_fid / rec_psnr: its reconstructions of the VAE's held-out "
                "images (rec_*_start: vae.pt's decoder); vs_decoded_* and vae_floor_*: vae.pt's decoder."]
               if tuned else [])))
        rd.mark_done(summary)
        rd.print("DONE")
        return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--data_path", default=None)
    ap.add_argument("--run_dir", default=None)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--vae_hours", type=float, default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--override", default=None)
    args = ap.parse_args(argv)
    cfg = Task3Config()
    if args.smoke:
        cfg = smoke_config(cfg)
    for k in ["dataset", "data_path", "run_dir", "stage", "hours", "labels", "max_steps", "device"]:
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    if args.vae_hours is not None:
        cfg.vae_stage.vae_hours = args.vae_hours
    cfg.force = args.force
    apply_overrides(cfg, parse_override(args.override))
    if args.smoke:  # smoke tests always start from scratch
        fresh_smoke_run(cfg.run_dir)
    return run(cfg)


if __name__ == "__main__":
    main()
