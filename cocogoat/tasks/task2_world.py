"""Task 2 - per-frame beta-VAE + latent world model (next-latent prediction), 64x64 video.

Stage ``vae``: beta-VAE (L1 + LPIPS + beta*KL with warm-up + EQ-VAE scale equivariance + RpGAN
               adversarial term with VQGAN-style adaptive weight after warm-up).
Stage ``wm`` : frozen VAE -> normalised latents -> factorised space-time transformer with EMA memory,
               trained with teacher-forced MSE + context-noise augmentation + a short self-rollout loss.

Datasets: ``mmnist`` (Colored Moving MNIST, generated) or ``shelter`` (the user's Shelterdataset.npz).

Usage (Colab):
    python -m cocogoat.tasks.task2_world --dataset mmnist
    python -m cocogoat.tasks.task2_world --dataset shelter
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cocogoat.data.augment import random_crops
from cocogoat.data.images import load_array_images
from cocogoat.data.video import (
    ClipBank,
    colored_moving_mnist,
    frames_to_segments,
    load_mnist_digits,
    resize_frames_gpu,
    synthetic_digits,
    validation_block,
)
from cocogoat.losses import rpgan_g_loss
from cocogoat.metrics.video import psnr, ssim
from cocogoat.models.gan2d import Discriminator, DiscriminatorConfig
from cocogoat.models.vae import VAE, VAEConfig, frames_per_pass, kl_divergence
from cocogoat.models.world import WorldModel, WorldModelConfig
from cocogoat.nn import count_params
from cocogoat.tasks.common import (
    DRIVE_ROOT,
    fresh_smoke_run,
    LOCAL_CACHE,
    USER_DATA,
    StepProfiler,
    apply_overrides,
    load_compatible,
    make_feature_fn,
    parse_override,
    rotate_old_error,
)
from cocogoat.train import (
    Every,
    RunDir,
    TrainClock,
    autocast,
    cosine_interp,
    describe_env,
    rng_state,
    save_grid,
    save_video_gif,
    seed_everything,
    set_optimizer_hparams,
    set_rng_state,
    setup_torch,
)
from cocogoat.train.adversarial import AdversarialTrainer, CriticSlot, make_adam
from cocogoat.tasks.task1_gan64 import PixelCritic


@dataclass
class Task2Config:
    run_root: str = str(DRIVE_ROOT / "runs" / "task2")
    dataset: str = "mmnist"                 # mmnist | shelter | array
    data_path: str = str(USER_DATA / "Shelterdataset.npz")
    data_key: str | None = None
    drive_cache: str = str(DRIVE_ROOT / "cache")
    resolution: int = 64
    stage: str = "all"                      # vae | wm | all
    # moving mnist
    mmnist_train_seqs: int = 10000
    mmnist_val_seqs: int = 256              # validation sequences, drawn from a held-back tenth of the train digits
    mmnist_test_seqs: int = 512
    mmnist_frames: int = 20
    # validation (checkpoint selection; the test clips only report): video datasets hold out a block of about
    # val_fraction of the frames from the end of the training range, aligned to scene cuts
    val_fraction: float = 0.05
    val_horizon: int = 16                   # frames generated from a clip_len-frame context
    val_clips: int = 128
    # VAE
    vae: VAEConfig = field(default_factory=VAEConfig)
    vae_hours: float = 0.75
    vae_batch: int = 128
    vae_lr: tuple = (2e-4, 2e-5)
    kl_weight: float = 1e-3
    kl_warmup: float = 0.15                 # fraction of the budget
    lpips_weight: float = 1.0
    eq_weight: float = 0.5
    eq_prob: float = 0.5
    adv_weight: float = 0.1
    adv_start: float = 0.35                 # fraction of the budget
    vae_gamma: float = 0.5
    # Train the VAE and its critic on independent random crops of this size (0 = whole frames). The VAE is fully
    # convolutional (ConvNeXt blocks, per-pixel LayerNorm; one attention block at the latent resolution), so a
    # step on half-side crops costs about a quarter (postmortem/bench/vae_cost.py). Evaluation, sample grids and
    # the latent statistics still use whole frames. Set it before the stage starts (the critic's shape depends on
    # it). A multiple of twice the VAE's downsampling factor (the EQ term halves the latent).
    vae_crop: int = 0
    vae_profile_steps: int = 0              # > 0: profile that many steps without and with the critic
                                            # (profile_critic_off/on.txt in the VAE folder; Task 5 review)
    vae_D: DiscriminatorConfig = field(default_factory=lambda: DiscriminatorConfig(
        channels={64: 64, 32: 128, 16: 256, 8: 256, 4: 256}, blocks=1, attn_res=(8,)))
    # world model
    wm: WorldModelConfig = field(default_factory=WorldModelConfig)
    wm_hours: float = 0.75
    wm_batch: int = 64
    clip_len: int = 16
    clip_stride: int = 1
    wm_lr: tuple = (3e-4, 3e-5)
    wm_warmup_steps: int = 300
    ctx_noise: float = 0.1
    rollout_k: int = 3
    rollout_weight: float = 0.5
    rollout_fraction: float = 0.25
    eval_context: int = 64                  # real frames given to the world model in evaluation
    eval_horizon: int = 64                  # frames it then generates autoregressively (any length)
    eval_clips: int = 256                   # held-out clips (capped so all of them fit in memory)
    eval_batch: int = 64                    # clips rolled out together (capped for long horizons)
    start_frame: int = 0                    # video datasets: drop the first N frames (e.g. Shelter's black intro)
    gif_clips: int = 4                      # evaluation rollouts also saved as an animated GIF (0 = none)
    gif_fps: float = 8.0
    # cadence / misc
    log_every: int = 50
    eval_minutes: float = 15.0
    ckpt_minutes: float = 15.0
    amp: bool = True
    metrics: str = "inception"
    seed: int = 0
    device: str | None = None
    smoke: bool = False
    force: bool = False
    max_steps: int = 0


def smoke_config(cfg: Task2Config) -> Task2Config:
    cfg.smoke = True
    cfg.vae = VAEConfig(channels=(16, 16, 32, 32), blocks=(1, 1, 1, 1), mid_blocks=1, heads=2, expansion=2.0)
    cfg.vae_D = DiscriminatorConfig(channels={64: 16, 32: 16, 16: 16, 8: 16, 4: 16}, blocks=1, attn_res=(8,),
                                    heads=2, expansion=2.0)
    cfg.wm = WorldModelConfig(dim=32, depth=1, heads=2)
    cfg.vae_batch, cfg.wm_batch = 8, 4
    cfg.mmnist_train_seqs, cfg.mmnist_test_seqs, cfg.mmnist_frames = 24, 8, 20
    cfg.clip_len = 8
    cfg.eval_context, cfg.eval_horizon, cfg.eval_clips = 4, 4, 4
    cfg.max_steps = cfg.max_steps or 6
    cfg.adv_start = 0.0
    cfg.log_every = 2
    cfg.eval_minutes = cfg.ckpt_minutes = 0.0
    cfg.metrics = "random"
    cfg.amp = False
    return cfg


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def video_banks(frames: np.ndarray, val_fraction: float, device, test_fraction: float = 0.1
                ) -> tuple[ClipBank, ClipBank | None, ClipBank, dict]:
    """Frames of one video -> (train, validation, test) banks. Test = the last ``test_fraction`` of the frames;
    validation = a block of about ``val_fraction`` cut from the end of the training range on scene cuts
    (``validation_block``); None when ``val_fraction`` is 0."""
    seg, train_mask, cuts = frames_to_segments(frames, test_fraction)
    test_mask = ~train_mask
    seg, val_mask = validation_block(seg, train_mask, cuts, val_fraction)
    train_mask = train_mask & ~val_mask
    info = {"frames": int(len(frames)), "cuts": int(len(cuts)), "train_frames": int(train_mask.sum()),
            "val_frames": int(val_mask.sum()), "test_frames": int(test_mask.sum())}
    val = ClipBank(frames[val_mask], seg[val_mask], device) if val_mask.any() else None
    return (ClipBank(frames[train_mask], seg[train_mask], device), val,
            ClipBank(frames[test_mask], seg[test_mask], device), info)


def load_banks(cfg: Task2Config, device: torch.device, rd: RunDir
               ) -> tuple[ClipBank, ClipBank | None, ClipBank, dict]:
    """(train, validation, test) clip banks and a summary. Validation picks checkpoints; test only reports."""
    if cfg.dataset == "mmnist":
        cache = LOCAL_CACHE / "mnist"
        if cfg.smoke:
            digits_tr, digits_te = synthetic_digits(256, 0), synthetic_digits(64, 1)
        else:
            digits_tr, digits_te = load_mnist_digits(cache, True), load_mnist_digits(cache, False)
        n_fit = int(len(digits_tr) * 0.9)  # the last tenth of the train digits is kept for validation sequences
        tr = colored_moving_mnist(digits_tr[:n_fit], cfg.mmnist_train_seqs, cfg.mmnist_frames, cfg.resolution, seed=0)
        te_frames = max(cfg.mmnist_frames, cfg.eval_context + cfg.eval_horizon)  # long enough for evaluation
        te = colored_moving_mnist(digits_te, cfg.mmnist_test_seqs, te_frames, cfg.resolution, seed=1)
        va = None
        if cfg.mmnist_val_seqs > 0:
            va_frames = max(cfg.mmnist_frames, cfg.clip_len + cfg.val_horizon)
            va = colored_moving_mnist(digits_tr[n_fit:], cfg.mmnist_val_seqs, va_frames, cfg.resolution, seed=2)
        info = {"train_frames": int(tr.shape[0] * tr.shape[1]), "test_frames": int(te.shape[0] * te.shape[1]),
                "val_frames": int(va.shape[0] * va.shape[1]) if va is not None else 0, "train_seqs": int(tr.shape[0])}
        return (ClipBank.from_sequences(tr, device), ClipBank.from_sequences(va, device) if va is not None else None,
                ClipBank.from_sequences(te, device), info)
    path = Path(cfg.data_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    drive_cache = Path(cfg.drive_cache) if Path(cfg.drive_cache).parent.exists() else None
    frames = np.asarray(load_array_images(path, cfg.data_key, cache_dir=LOCAL_CACHE, drive_cache=drive_cache))
    rd.print(f"frames {frames.shape} from {path.name}")
    if cfg.start_frame:
        if cfg.start_frame >= len(frames):
            raise ValueError(f"start_frame {cfg.start_frame} >= number of frames {len(frames)}")
        frames = frames[cfg.start_frame:]
        rd.print(f"dropped the first {cfg.start_frame} frames -> {len(frames)} frames")
    if frames.shape[1] != cfg.resolution or frames.shape[2] != cfg.resolution:
        t = torch.from_numpy(frames).permute(0, 3, 1, 2)
        out = []
        for i in range(0, len(t), 2048):
            out.append(resize_frames_gpu(t[i:i + 2048].to(device), cfg.resolution).cpu())
        frames = torch.cat(out).permute(0, 2, 3, 1).numpy()
    train, val, test, info = video_banks(frames, cfg.val_fraction, device)
    rd.print(f"scene cuts detected: {info['cuts']}; train {info['train_frames']} / validation {info['val_frames']} / "
             f"test {info['test_frames']} frames")
    return train, val, test, info


# --------------------------------------------------------------------------------------
# Stage 1: VAE
# --------------------------------------------------------------------------------------

def adaptive_weight(nll: torch.Tensor, g_loss: torch.Tensor, last_layer: torch.Tensor) -> torch.Tensor:
    """VQGAN: balance adversarial and reconstruction gradients at the decoder's last layer.

    The reference definition. train_vae uses vae_backward, which gives the same weight and gradients for less."""
    g1 = torch.autograd.grad(nll, last_layer, retain_graph=True)[0]
    g2 = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    return (g1.norm() / (g2.norm() + 1e-4)).clamp(0.0, 1e4).detach()


def vae_backward(x_rec: torch.Tensor, nll: torch.Tensor, reg: torch.Tensor, g_loss: torch.Tensor,
                 last_layer: torch.Tensor, adv_weight: float) -> torch.Tensor:
    """Backward pass of nll + reg + w * g_loss, where w = adv_weight * adaptive_weight(nll, g_loss, last_layer)
    (detached). Gives the same gradients as adaptive_weight() followed by .backward(), and returns w.

    nll and g_loss reach the parameters only through x_rec; reg holds the terms that do not (the KL, the EQ
    term). adaptive_weight() differentiates each loss down to the last layer, and .backward() then runs the same
    LPIPS-VGG and critic passes again: two backward passes through each per step (44 of 469 GFLOP per 256 px
    image; bench/vae_cost.py). Here each loss's gradient at x_rec is taken once (and its graph freed). Both
    last-layer gradients then follow from it through the last layer alone, and the combined gradient goes on into
    the VAE."""
    d_nll = torch.autograd.grad(nll, x_rec)[0]
    d_adv = torch.autograd.grad(g_loss, x_rec)[0]
    g1 = torch.autograd.grad(x_rec, last_layer, d_nll, retain_graph=True)[0]
    g2 = torch.autograd.grad(x_rec, last_layer, d_adv, retain_graph=True)[0]
    w = (g1.norm() / (g2.norm() + 1e-4)).clamp(0.0, 1e4).detach() * adv_weight
    tensors, grads = [x_rec], [d_nll + w * d_adv]
    if reg.requires_grad:
        tensors.append(reg)
        grads.append(torch.ones_like(reg))
    torch.autograd.backward(tensors, grads)
    return w


def train_vae(cfg: Task2Config, train: ClipBank, test: ClipBank, device: torch.device, run_dir: Path) -> Path:
    rd = RunDir(run_dir, config=cfg)
    out_path = run_dir / "vae.pt"
    with rd.capture_errors():
        if rd.done and out_path.exists() and not cfg.force:
            rd.print("VAE stage already DONE")
            return out_path
        from cocogoat.losses.perceptual import PerceptualLoss

        vae = VAE(cfg.vae).to(device)
        if cfg.vae_crop:
            assert cfg.vae_crop <= cfg.resolution and cfg.vae_crop % (2 * cfg.vae.downsample) == 0, \
                (cfg.vae_crop, cfg.resolution, cfg.vae.downsample)
        cfg.vae_D.resolution = cfg.vae_crop or cfg.resolution
        D = Discriminator(cfg.vae_D).to(device)
        rd.print(f"VAE params {count_params(vae) / 1e6:.2f}M, D params {count_params(D) / 1e6:.2f}M")
        lpips = PerceptualLoss(device, random_weights=cfg.metrics == "random")
        opt = torch.optim.AdamW(vae.parameters(), lr=cfg.vae_lr[0], betas=(0.5, 0.9), weight_decay=0.0)
        opt_D = make_adam(D.parameters(), cfg.vae_lr[0], 0.99)
        critic = PixelCritic(D, "translation,cutout", 0.3)
        slot = CriticSlot("vaeD", critic, opt_D, gamma=cfg.vae_gamma)
        trainer = AdversarialTrainer([slot], device, amp=cfg.amp, reg_every=4)
        step, elapsed = 0, 0.0
        st = rd.load_checkpoint()
        # A checkpoint from another architecture (e.g. VAEConfig.up or vae_crop changed mid-stage) is archived and
        # the stage starts over, instead of failing on the state_dict.
        if load_compatible(rd, {"vae": vae, "D": D, "opt": opt, "opt_D": opt_D}, st):
            step, elapsed = st["step"], st["elapsed"]
            set_rng_state(st["rng"])
            rd.print(f"resumed VAE at step {step}")
        clock = TrainClock(elapsed)
        budget = cfg.vae_hours * 3600
        fixed = test.sample_frames(32, xflip=False) if len(test) >= 32 else train.sample_frames(32, xflip=False)
        ckpt_timer, eval_timer = Every(cfg.ckpt_minutes * 60), Every(cfg.eval_minutes * 60)

        def checkpoint():
            rd.save_checkpoint({"vae": vae.state_dict(), "D": D.state_dict(), "opt": opt.state_dict(),
                                "opt_D": opt_D.state_dict(), "step": step, "elapsed": clock.now(), "rng": rng_state()})

        def recon_grid(tag):
            vae.eval()
            with torch.no_grad(), autocast(device, cfg.amp):
                rec = vae(fixed, sample=False)[0].float()
            vae.train()
            pair = torch.stack([fixed, rec], 1).flatten(0, 1)  # alternate original / reconstruction
            save_grid(pair, rd.path / "samples" / f"recon_{tag}.png", nrow=8,
                      col_labels=["real", "VAE recon"] * 4, legend=[("held-out frames: real | reconstruction", (255, 255, 255))])

        t_log = time.time()
        profiler = StepProfiler(rd.path, cfg.vae_profile_steps, device)
        clock.start()
        while True:
            progress = clock.now() / budget
            if (cfg.max_steps and step >= cfg.max_steps) or (not cfg.max_steps and progress >= 1):
                break
            profiler.step("critic_on" if progress >= cfg.adv_start else "critic_off")
            lr = cosine_interp(*cfg.vae_lr, progress)
            set_optimizer_hparams(opt, lr=lr)
            set_optimizer_hparams(opt_D, lr=lr)
            x = random_crops(train.sample_frames(cfg.vae_batch), cfg.vae_crop)
            with autocast(device, cfg.amp):
                x_rec, mean, logvar, z = vae(x)
            x_rec = x_rec.float()
            rec = (x - x_rec).abs().mean()
            lp = lpips(x_rec, x)
            kl = kl_divergence(mean, logvar)
            beta = cfg.kl_weight * min(1.0, progress / max(cfg.kl_warmup, 1e-8))
            nll = rec + cfg.lpips_weight * lp
            reg = beta * kl  # the loss terms that do not pass through x_rec
            stats = {"rec_l1": float(rec), "lpips": float(lp), "kl": float(kl), "beta": beta, "lr": lr,
                     "post_std": float((0.5 * logvar).exp().mean())}
            if cfg.eq_weight > 0 and torch.rand(()) < cfg.eq_prob:
                # EQ-VAE: decoding a 2x-downscaled latent must give the 2x-downscaled image
                with autocast(device, cfg.amp):
                    x_half = vae.decode(F.avg_pool2d(z, 2)).float()
                target = F.interpolate(x, scale_factor=0.5, mode="bilinear", antialias=True, align_corners=False)
                eq = (x_half - target).abs().mean() + cfg.lpips_weight * lpips(x_half, target)
                reg = reg + cfg.eq_weight * eq
                stats["eq"] = float(eq)
            adv_on = progress >= cfg.adv_start
            opt.zero_grad(set_to_none=True)
            if adv_on:
                for p in D.parameters():
                    p.requires_grad_(False)
                with autocast(device, cfg.amp):
                    lr_ = D(critic.encode({"img": x})["img"]).detach()
                    lf_ = D(critic.encode({"img": x_rec})["img"])
                g_adv = rpgan_g_loss(lr_, lf_)
                w = vae_backward(x_rec, nll, reg, g_adv, vae.decoder.out.weight, cfg.adv_weight)
                stats.update(g_adv=float(g_adv), adv_w=float(w))
            else:
                (nll + reg).backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step()
            if adv_on:
                stats.update(trainer.d_step({"img": x}, {"img": x_rec.detach()}, None, step))
            step += 1
            if step % cfg.log_every == 0:
                stats["it_per_s"] = cfg.log_every / max(time.time() - t_log, 1e-9)
                t_log = time.time()
                rd.log_metrics(kind="vae_train", step=step, hours=clock.now() / 3600, **stats)
                rd.write_status(stage="vae", step=step, hours=clock.now() / 3600, budget_hours=cfg.vae_hours, **stats)
                if step % (cfg.log_every * 10) == 0 or cfg.max_steps:
                    rd.print(f"vae step {step} " + " ".join(f"{k}={v:.4g}" for k, v in stats.items()))
            if eval_timer():
                clock.pause()
                recon_grid(f"step{step:06d}")
                clock.start()
            if ckpt_timer():
                clock.pause()
                checkpoint()
                clock.start()
        profiler.close()
        clock.pause()
        checkpoint()
        vae.eval()
        vae.fit_latent_stats(train.sample_frames(512, xflip=False) for _ in range(8 if not cfg.smoke else 1))
        torch.save({"vae": vae.state_dict(), "vae_config": dataclasses.asdict(cfg.vae)}, out_path)
        recon_grid("final")
        metrics = evaluate_vae(cfg, vae, test, device, rd)
        rd.write_json("vae_metrics.json", metrics)
        rd.mark_done(metrics)
        rd.print(f"VAE done: {metrics}")
        return out_path


@torch.no_grad()
def evaluate_vae(cfg: Task2Config, vae: VAE, test: ClipBank, device: torch.device, rd: RunDir) -> dict:
    from cocogoat.metrics.artifacts import seam_ratio
    from cocogoat.metrics.fid import ImageEvaluator
    from cocogoat.metrics.video import LPIPSMetric

    lp = LPIPSMetric(device, random_weights=cfg.metrics == "random")
    n = min(len(test), 10000 if not cfg.smoke else 32)
    bs = min(256, frames_per_pass(cfg.resolution, cfg.resolution))  # 256 frames at 64 px, 32 at 256 px
    ps, ss, ls = [], [], []
    recs = []
    for i in range(0, n, bs):
        x = ClipBank.to_float(test.frames[i:min(i + bs, n)])
        with autocast(device, cfg.amp):
            r = vae(x, sample=False)[0].float().clamp(-1, 1)
        ps.append(psnr(r, x))
        ss.append(ssim(r, x))
        ls.append(lp(r, x))
        recs.append(r)
    feat = make_feature_fn(cfg.metrics, device)
    real_iter = (ClipBank.to_float(test.frames[i:min(i + 256, n)]) for i in range(0, n, 256))
    ev = ImageEvaluator(feat, real_iter, max_real=n)
    recs = torch.cat(recs)
    fake_feats = np.concatenate([feat(recs[i:i + 256]).cpu().numpy() for i in range(0, len(recs), 256)])
    rfid = ev.score_features(fake_feats, kid_subset=min(1000, n))["fid"]
    seams = seam_ratio(recs[:1024], vae.cfg.downsample)  # latent-cell seams of reconstructions (1.0 = none)
    seams_real = seam_ratio(ClipBank.to_float(test.frames[:min(n, 1024)]), vae.cfg.downsample)
    return {"psnr": float(torch.cat(ps).mean()), "ssim": float(torch.cat(ss).mean()),
            "lpips": float(torch.cat(ls).mean()), "rfid": rfid, "n_frames": n,
            "seam_v": seams["seam_v"], "seam_h": seams["seam_h"],
            "seam_v_real": seams_real["seam_v"], "seam_h_real": seams_real["seam_h"],
            "latent_mean": vae.latent_mean.tolist(), "latent_std": vae.latent_std.tolist()}


# --------------------------------------------------------------------------------------
# Stage 2: world model
# --------------------------------------------------------------------------------------

@torch.no_grad()
def encode_clips(vae: VAE, clips: torch.Tensor, amp: bool, device) -> torch.Tensor:
    b, t = clips.shape[:2]
    with autocast(device, amp):
        z = vae.encode_normalized(clips.flatten(0, 1), sample=False)
    return z.float().view(b, t, *z.shape[1:])


@torch.no_grad()
def decode_latents(vae: VAE, z: torch.Tensor, amp: bool, device) -> torch.Tensor:
    b, t = z.shape[:2]
    with autocast(device, amp):
        x = vae.decode_normalized(z.flatten(0, 1))
    return x.float().clamp(-1, 1).view(b, t, *x.shape[1:])


def fit_lengths(bank: ClipBank, context: int, horizon: int, stride: int, want: int) -> tuple[int, int]:
    """(context, horizon) shortened until at least ``want`` cut-free clips of that length exist in ``bank``.

    Every generated frame needs a ground-truth frame, so a clip may not cross a scene cut. If too few clips of
    the requested length exist, the longest length with at least ``want`` clips (or the longest possible) is
    used, split between context and horizon in the requested proportion. Unchanged when enough clips fit.
    """
    c, h = context, horizon
    n = lambda length: len(bank.valid_starts(length, stride))  # noqa: E731
    if n(c + h) >= want:
        return c, h
    lengths = [L for L in range(c + h - 1, 1, -1) if n(L) > 0]
    if not lengths:
        raise ValueError("no clip has even 2 frames without a scene cut")
    good = [L for L in lengths if n(L) >= want]
    L = good[0] if good else lengths[0]
    if n(c + h) > 0 and L < c + h and not good:
        return c, h  # some clips of the requested length exist and no shorter length helps
    new_c = min(c, max(1, round(L * c / (c + h))))
    new_h = L - new_c
    if new_h < 1:
        new_c, new_h = L - 1, 1
    return new_c, new_h


def fit_eval_length(cfg: Task2Config, test: ClipBank, rd: RunDir, min_clips: int = 16) -> None:
    """Shorten eval_context + eval_horizon when the held-out shots are shorter than that (``fit_lengths``)."""
    c, h = cfg.eval_context, cfg.eval_horizon
    try:
        new_c, new_h = fit_lengths(test, c, h, cfg.clip_stride, min(cfg.eval_clips, min_clips))
    except ValueError:
        raise ValueError("no held-out clip has even 2 frames without a scene cut") from None
    if (new_c, new_h) != (c, h):
        n = len(test.valid_starts(c + h, cfg.clip_stride))
        m = len(test.valid_starts(new_c + new_h, cfg.clip_stride))
        rd.print(f"WARNING: only {n} held-out clips have {c + h} frames without a scene cut; evaluating with "
                 f"eval_context {new_c} + eval_horizon {new_h} ({m} clips) instead of {c} + {h}")
        cfg.eval_context, cfg.eval_horizon = new_c, new_h


@torch.no_grad()
def validation_score(cfg: Task2Config, vae: VAE, wm, clips: torch.Tensor, context: int, device) -> float:
    """Checkpoint-selection score (lower is better): mean latent MSE of rollouts on the validation clips.

    ``clips`` (N, context + horizon, 3, H, W); the world model gets ``context`` real frames and generates the rest.
    """
    errs = []
    nb = max(1, min(cfg.eval_batch, 1024 // clips.shape[1]))
    for i in range(0, clips.shape[0], nb):
        z = encode_clips(vae, clips[i:i + nb], cfg.amp, device)
        with autocast(device, cfg.amp):
            pred = wm.rollout(z[:, :context], z.shape[1] - context).float()
        errs.append((pred - z[:, context:]).square().mean(dim=(1, 2, 3, 4)))
    return float(torch.cat(errs).mean())


def validation_clips(cfg: Task2Config, val: ClipBank | None, rd: RunDir) -> tuple[torch.Tensor | None, int]:
    """Fixed validation clips (clip_len context + val_horizon generated, shortened to fit the shots) or None."""
    if val is None:
        rd.print("WARNING: no validation frames: wm_best.pt is not written (only the final model is reported)")
        return None, 0
    want = min(cfg.val_clips, 16)
    try:
        c, h = fit_lengths(val, cfg.clip_len, cfg.val_horizon, cfg.clip_stride, want)
    except ValueError:
        rd.print("WARNING: the validation block has no 2-frame clip: wm_best.pt is not written")
        return None, 0
    length = c + h
    n_avail = len(val.valid_starts(length, cfg.clip_stride))
    n = max(1, min(cfg.val_clips, n_avail, (16384 * 64 * 64) // (length * cfg.resolution ** 2)))
    rd.print(f"validation (checkpoint selection): {n} clips x ({c} context + {h} generated) frames")
    return val.fixed_clips(n, length, cfg.clip_stride, seed=0), c


def world_model_loss(cfg: Task2Config, wm: WorldModel, z: torch.Tensor, z_in: torch.Tensor,
                     device) -> tuple[torch.Tensor, dict]:
    """Training loss on a batch of clips z (B, clip_len, C, h, w); z_in is z with context noise.

    Teacher-forced next-latent MSE plus a short self-rollout loss on a fraction of the batch. The model only
    ever gets clip_len - 1 frames (the last frame of a clip is a target, never an input), so every temporal
    position it is given here is supervised, and cfg.wm.max_frames = clip_len - 1 keeps rollouts on them.
    """
    with autocast(device, cfg.amp):
        pred = wm(z_in[:, :-1]).float()
    loss_tf = F.mse_loss(pred, z[:, 1:])
    loss, stats = loss_tf, {"tf_mse": float(loss_tf.detach())}
    if cfg.rollout_k > 0 and cfg.rollout_weight > 0:
        br = max(1, int(z.shape[0] * cfg.rollout_fraction))
        k = cfg.rollout_k
        with autocast(device, cfg.amp):  # key/value cache: clip_len - 1 frame-passes instead of k windows
            preds = wm.rollout_cached(z_in[:br, :cfg.clip_len - k], k).float()
        loss_ro = F.mse_loss(preds, z[:br, cfg.clip_len - k:])
        loss = loss + cfg.rollout_weight * loss_ro
        stats["rollout_mse"] = float(loss_ro.detach())
    return loss, stats


def train_world_model(cfg: Task2Config, vae_path: Path, train: ClipBank, val: ClipBank | None, test: ClipBank,
                      device: torch.device, run_dir: Path) -> dict:
    rd = RunDir(run_dir, config=cfg)
    with rd.capture_errors():
        if rd.done and not cfg.force:
            rd.print("world-model stage already DONE")
            return {}
        from cocogoat.models.vae import load_vae

        vae = load_vae(str(vae_path), device).requires_grad_(False)
        f = vae.cfg.downsample
        cfg.wm.latent_channels = vae.cfg.latent_channels
        cfg.wm.latent_size = cfg.resolution // f
        # The model is given at most clip_len - 1 frames: the positions training supervises (the last frame of a
        # clip is only a target). Rollouts slide that window and older frames reach the model through the EMA
        # memory. (The old max(clip_len, eval_context + 1) put every evaluation prediction on positions that
        # training never reached: pos_t rows past clip_len - 2 only ever saw weight decay.)
        cfg.wm.max_frames = cfg.clip_len - 1
        wm = WorldModel(cfg.wm).to(device)
        rd.print(f"world model params {count_params(wm) / 1e6:.2f}M; latent {cfg.wm.latent_channels}x"
                 f"{cfg.wm.latent_size}x{cfg.wm.latent_size}; clip {cfg.clip_len}")
        opt = torch.optim.AdamW(wm.parameters(), lr=cfg.wm_lr[0], betas=(0.9, 0.95), weight_decay=0.01)
        step, elapsed, best = 0, 0.0, float("inf")
        st = rd.load_checkpoint()
        if st is not None:
            wm.load_state_dict(st["wm"])
            opt.load_state_dict(st["opt"])
            step, elapsed, best = st["step"], st["elapsed"], st.get("best_val", best)
            set_rng_state(st["rng"])
            rd.print(f"resumed world model at step {step}")
        elif (rd.path / "wm_best.pt").exists():
            (rd.path / "wm_best.pt").unlink()  # a previous run's pick, possibly made on the test clips
        val_clips, val_context = validation_clips(cfg, val, rd)
        fit_eval_length(cfg, test, rd)
        eval_len = cfg.eval_context + cfg.eval_horizon
        n_avail = len(test.valid_starts(eval_len, cfg.clip_stride))
        # clips are kept on the GPU as float: cap the total number of frames (~0.8 GB at 64 px)
        n_eval = max(1, min(cfg.eval_clips, n_avail, (16384 * 64 * 64) // (eval_len * cfg.resolution ** 2)))
        eval_clips = test.fixed_clips(n_eval, eval_len, cfg.clip_stride, seed=0)
        rd.print(f"evaluation: {n_eval} held-out clips x ({cfg.eval_context} context + {cfg.eval_horizon} "
                 f"generated) frames")
        clock = TrainClock(elapsed)
        budget = cfg.wm_hours * 3600
        ckpt_timer, eval_timer = Every(cfg.ckpt_minutes * 60), Every(cfg.eval_minutes * 60)

        def checkpoint():
            rd.save_checkpoint({"wm": wm.state_dict(), "opt": opt.state_dict(), "step": step, "elapsed": clock.now(),
                                "best_val": best, "rng": rng_state(), "wm_config": dataclasses.asdict(cfg.wm)})

        def evaluate(tag: str) -> dict:
            """Test metrics are only reported; the checkpoint is chosen on the validation clips."""
            nonlocal best
            wm.eval()
            m = evaluate_world_model(cfg, vae, wm, eval_clips, device, rd, tag)
            v = validation_score(cfg, vae, wm, val_clips, val_context, device) if val_clips is not None else None
            wm.train()
            rd.log_metrics(kind="wm_eval", step=step, hours=clock.now() / 3600, tag=tag, val_latent_mse=v, **m)
            if v is not None and v < best:
                best = v
                torch.save({"wm": wm.state_dict(), "wm_config": dataclasses.asdict(cfg.wm), "step": step,
                            "val_score": v}, rd.path / "wm_best.pt")
            rd.print(f"[wm eval {tag}] " + (f"val_latent_mse={v:.4f} " if v is not None else "") +
                     f"latent_mse model={np.mean(m['model_latent_mse']):.4f} "
                     f"copy={np.mean(m['copy_latent_mse']):.4f} psnr model={np.mean(m['model_psnr']):.2f} "
                     f"decoded-copy={np.mean(m['copydec_psnr']):.2f} pixel-copy={np.mean(m['copypix_psnr']):.2f} "
                     f"vae_upper={np.mean(m['vae_psnr']):.2f}")
            return m

        t_log = time.time()
        clock.start()
        while True:
            progress = clock.now() / budget
            if (cfg.max_steps and step >= cfg.max_steps) or (not cfg.max_steps and progress >= 1):
                break
            warm = min(1.0, (step + 1) / cfg.wm_warmup_steps)
            lr = cosine_interp(*cfg.wm_lr, progress) * warm
            set_optimizer_hparams(opt, lr=lr)
            clips = train.sample_clips(cfg.wm_batch, cfg.clip_len, cfg.clip_stride)
            z = encode_clips(vae, clips, cfg.amp, device)
            sigma = torch.rand(z.shape[0], 1, 1, 1, 1, device=device) * cfg.ctx_noise
            z_in = z + sigma * torch.randn_like(z)
            loss, stats = world_model_loss(cfg, wm, z, z_in, device)
            stats["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0))
            opt.step()
            step += 1
            if step % cfg.log_every == 0:
                stats["it_per_s"] = cfg.log_every / max(time.time() - t_log, 1e-9)
                t_log = time.time()
                rd.log_metrics(kind="wm_train", step=step, hours=clock.now() / 3600, **stats)
                rd.write_status(stage="wm", step=step, hours=clock.now() / 3600, budget_hours=cfg.wm_hours, **stats)
                if step % (cfg.log_every * 10) == 0 or cfg.max_steps:
                    rd.print(f"wm step {step} " + " ".join(f"{k}={v:.4g}" for k, v in stats.items()))
            if eval_timer():
                clock.pause()
                evaluate(f"step{step:06d}")
                clock.start()
            if ckpt_timer():
                clock.pause()
                checkpoint()
                clock.start()
        clock.pause()
        checkpoint()
        final = evaluate("final")
        torch.save({"wm": wm.state_dict(), "wm_config": dataclasses.asdict(cfg.wm)}, rd.path / "wm_final.pt")
        rd.write_json("wm_metrics.json", final)
        write_wm_report(rd, final)
        best_val = None
        if val_clips is not None and (rd.path / "wm_best.pt").exists():
            bst = torch.load(rd.path / "wm_best.pt", map_location=device, weights_only=False)
            wm.load_state_dict(bst["wm"])
            wm.eval()
            best_val = {**evaluate_world_model(cfg, vae, wm, eval_clips, device, rd, "best_val"),
                        "step": bst["step"], "val_score": bst["val_score"]}
            rd.write_json("wm_best_val_metrics.json", best_val)
            write_wm_report(rd, best_val, name="report_best_val.md",
                            title=f"checkpoint chosen on the validation clips (step {bst['step']})")
            rd.print(f"[wm best_val] step {bst['step']} val_latent_mse={bst['val_score']:.4f} test latent_mse "
                     f"model={np.mean(best_val['model_latent_mse']):.4f} copy={np.mean(best_val['copy_latent_mse']):.4f}")
        rd.mark_done({"final": final, "best_val": best_val})
        return final


@torch.no_grad()
def evaluate_world_model(cfg: Task2Config, vae: VAE, wm: WorldModel, clips: torch.Tensor, device, rd: RunDir,
                         tag: str, spans: dict | None = None) -> dict:
    """Autoregressive rollouts on fixed held-out clips.

    Returns per-horizon averages for every metric, plus ``per_clip[span][metric]``: per-clip averages over
    each horizon span (``spans`` = {name: (first, last+1)} in generated-frame indices; "all" is always
    included). Every model is evaluated on the same fixed clips, so per-clip values allow paired comparisons.
    """
    from cocogoat.metrics.video import LPIPSMetric

    lp = LPIPSMetric(device, random_weights=cfg.metrics == "random")
    c, h = cfg.eval_context, cfg.eval_horizon
    # Baselines. "copy" = repeat the last context frame:
    #   copy_latent_mse   - in latent space (fair: same space as the model's prediction)
    #   copydec_*         - the copied latent decoded by the same VAE (fair pixel-space baseline: any latent
    #                       model, including a perfect "copy" predictor, pays the decoder's reconstruction error)
    #   copypix_*         - the copied *real* frame (reference only: no latent model can reach it)
    #   vae_psnr          - decoded ground-truth latents (upper bound of any latent model)
    res = {k: [] for k in ["model_latent_mse", "copy_latent_mse", "model_psnr", "copydec_psnr", "copypix_psnr",
                           "vae_psnr", "model_ssim", "copydec_ssim", "copypix_ssim", "model_lpips", "copydec_lpips",
                           "copypix_lpips"]}
    per_clip = {k: [] for k in res}
    strips = []
    nb = max(1, min(cfg.eval_batch, 1024 // (c + h)))  # batched rollout; ~1k frames per pass for long horizons
    for i in range(0, clips.shape[0], nb):
        x = clips[i:i + nb]
        z = encode_clips(vae, x, cfg.amp, device)
        with autocast(device, cfg.amp):
            pred = wm.rollout(z[:, :c], h).float()
        gt_z = z[:, c:]
        copy_z = z[:, c - 1:c].expand_as(gt_z)
        x_pred = decode_latents(vae, pred, cfg.amp, device)
        x_vae = decode_latents(vae, gt_z, cfg.amp, device)
        x_gt = x[:, c:]
        x_copypix = x[:, c - 1:c].expand_as(x_gt)
        x_copydec = decode_latents(vae, z[:, c - 1:c], cfg.amp, device).expand_as(x_gt)
        for name, val in [("model_latent_mse", (pred - gt_z).square().mean(dim=(2, 3, 4))),
                          ("copy_latent_mse", (copy_z - gt_z).square().mean(dim=(2, 3, 4)))]:
            per_clip[name].append(val)
        flat = lambda t: t.flatten(0, 1)  # noqa: E731
        bsz = x_gt.shape[0]
        per_clip["vae_psnr"].append(psnr(flat(x_vae), flat(x_gt)).view(bsz, h))
        for name, xs in (("model", x_pred), ("copydec", x_copydec), ("copypix", x_copypix)):
            per_clip[f"{name}_psnr"].append(psnr(flat(xs), flat(x_gt)).view(bsz, h))
            per_clip[f"{name}_ssim"].append(ssim(flat(xs), flat(x_gt)).view(bsz, h))
            per_clip[f"{name}_lpips"].append(lp(flat(xs), flat(x_gt)).view(bsz, h))
        if not strips:
            for j in range(min(max(4, cfg.gif_clips), bsz)):
                strips += [x[j, :c].cpu(), x_gt[j].cpu(), x_pred[j].cpu()]
    for k in res:
        res[k] = torch.cat(per_clip[k]).mean(0).tolist()  # per-horizon averages
    # per-clip averages over horizon spans (same fixed clips for every model => paired comparisons / CIs)
    spans = {"all": (0, h), **(spans or {})}
    keep = ("model_latent_mse", "copy_latent_mse", "model_psnr", "copydec_psnr", "model_lpips", "copydec_lpips")
    res["per_clip"] = {name: {k: torch.cat(per_clip[k])[:, lo:hi].mean(1).tolist() for k in keep}
                       for name, (lo, hi) in spans.items() if 0 <= lo < hi <= h}
    # visual strips: for 4 clips -> rows: context, ground truth future, predicted future
    rows = []
    for j in range(0, len(strips), 3):
        ctx, gt, pr = strips[j:j + 3]
        rows += [torch.cat([ctx, gt]), torch.cat([ctx, pr])]
    if rows:
        GREEN, RED, GREY = (0, 170, 0), (220, 0, 0), (128, 128, 128)
        n_rows = min(len(rows), 8)
        step_lab = max(1, (c + h) // 16)
        save_grid(torch.cat(rows[:n_rows]), rd.path / "samples" / f"rollout_{tag}.png", nrow=c + h, max_side=8192,
                  row_labels=[f"clip {j // 2 + 1} {'real' if j % 2 == 0 else 'model'}" for j in range(n_rows)],
                  col_labels=[(f"t{t - c + 1:+d}" if t >= c else f"t{t - c + 1}") if (t - c) % step_lab == 0 or t == 0
                              else "" for t in range(c + h)],
                  col_colors=[GREEN] * c + [RED] * h,
                  legend=[(f"context: {c} real frames given to the model", GREEN),
                          (f"future: {h} frames (row 'real' = ground truth, row 'model' = world-model rollout)", RED)])
    n_gif = min(cfg.gif_clips, len(rows) // 2)
    if n_gif:
        # one column per clip: top = real video, bottom = context + world-model rollout.
        # Border: grey = real frame, green = context given to the model, red = generated frame.
        vids = torch.stack(rows[0:2 * n_gif:2] + rows[1:2 * n_gif:2])  # (2*n, c+h, 3, H, W)
        colours = torch.zeros(2 * n_gif, c + h, 3, dtype=torch.uint8)
        colours[:n_gif] = torch.tensor([128, 128, 128], dtype=torch.uint8)
        colours[n_gif:, :c] = torch.tensor([0, 200, 0], dtype=torch.uint8)
        colours[n_gif:, c:] = torch.tensor([220, 0, 0], dtype=torch.uint8)
        save_video_gif(vids, rd.path / "samples" / f"rollout_{tag}.gif", nrow=n_gif, fps=cfg.gif_fps,
                       borders=colours, row_labels=["real", "model"],
                       captions=[f"frame {t + 1}/{c + h}: " + ("context" if t < c else f"generated +{t - c + 1}")
                                 for t in range(c + h)],
                       legend=[("real", (128, 128, 128)), ("context", (0, 200, 0)), ("generated", (220, 0, 0))])
    res["context"], res["horizon"] = c, h
    return res


def write_wm_report(rd: RunDir, m: dict, name: str = "report.md", title: str = "final model") -> None:
    h = m["horizon"]
    lines = [f"# Task 2 - world model rollout metrics ({title})", "",
             f"Context {m['context']} frames, autoregressive horizon {h}. Baselines repeat the last observed frame: "
             "'decoded copy' decodes its latent with the same VAE (the fair baseline: a latent model that predicts "
             "'no motion' scores exactly this), 'pixel copy' repeats the real frame (reference only, out of reach of "
             "any latent model), 'VAE-recon' decodes the ground-truth latents (upper bound).",
             "", "| t+k | latent MSE model | latent MSE copy | PSNR model | PSNR decoded copy | PSNR pixel copy | "
             "PSNR VAE-recon | SSIM model | SSIM decoded copy | LPIPS model | LPIPS decoded copy | LPIPS pixel copy |",
             "|" + "---|" * 12]
    for k in range(h):
        lines.append(f"| {k + 1} | {m['model_latent_mse'][k]:.4f} | {m['copy_latent_mse'][k]:.4f} | "
                     f"{m['model_psnr'][k]:.2f} | {m['copydec_psnr'][k]:.2f} | {m['copypix_psnr'][k]:.2f} | "
                     f"{m['vae_psnr'][k]:.2f} | {m['model_ssim'][k]:.3f} | {m['copydec_ssim'][k]:.3f} | "
                     f"{m['model_lpips'][k]:.3f} | {m['copydec_lpips'][k]:.3f} | {m['copypix_lpips'][k]:.3f} |")
    (rd.path / name).write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------

def run(cfg: Task2Config) -> dict:
    device = setup_torch(cfg.device)
    seed_everything(cfg.seed)
    root = Path(cfg.run_root) / cfg.dataset
    root.mkdir(parents=True, exist_ok=True)
    for sub in ("vae", "wm"):
        (root / sub).mkdir(exist_ok=True)
        rotate_old_error(root / sub)
    rd = RunDir(root, config=cfg)
    with rd.capture_errors():
        rd.print(f"env: {describe_env()}")
        if cfg.dataset == "mmnist":
            if cfg.smoke:  # training clips must fit in the (short) training sequences
                cfg.clip_len = min(max(cfg.clip_len, cfg.eval_context + cfg.eval_horizon), cfg.mmnist_frames)
        train, val, test, info = load_banks(cfg, device, rd)
        rd.write_json("data_info.json", info)
        vae_path = root / "vae" / "vae.pt"
        if cfg.stage in ("vae", "all"):
            vae_path = train_vae(cfg, train, test, device, root / "vae")
        out = {}
        if cfg.stage in ("wm", "all"):
            out = train_world_model(cfg, vae_path, train, val, test, device, root / "wm")
        rd.print("task 2 finished for", cfg.dataset)
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--data_path", default=None)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--run_root", default=None)
    ap.add_argument("--vae_hours", type=float, default=None)
    ap.add_argument("--wm_hours", type=float, default=None)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval_context", type=int, default=None, help="real frames given before generation")
    ap.add_argument("--eval_horizon", type=int, default=None, help="frames generated in evaluation")
    ap.add_argument("--eval_clips", type=int, default=None)
    ap.add_argument("--eval_batch", type=int, default=None, help="clips generated together")
    ap.add_argument("--start_frame", type=int, default=None, help="drop the first N frames of a video dataset")
    ap.add_argument("--gif_clips", type=int, default=None, help="evaluation clips saved as an animated GIF (0 = none)")
    ap.add_argument("--gif_fps", type=float, default=None, help="frame rate of the evaluation GIFs")
    ap.add_argument("--override", default=None)
    args = ap.parse_args(argv)
    cfg = Task2Config()
    if args.smoke:
        cfg = smoke_config(cfg)
    for k in ["dataset", "data_path", "stage", "run_root", "vae_hours", "wm_hours", "max_steps", "device"]:
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    if cfg.dataset == "mmnist" and not args.smoke:
        cfg.clip_len, cfg.eval_context, cfg.eval_horizon = 20, 10, 10
    for k in ["eval_context", "eval_horizon", "eval_clips", "eval_batch", "start_frame", "gif_clips", "gif_fps"]:
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    cfg.force = args.force
    apply_overrides(cfg, parse_override(args.override))
    if args.smoke:  # smoke tests always start from scratch
        fresh_smoke_run(Path(cfg.run_root) / cfg.dataset, root=cfg.run_root)
    return run(cfg)


if __name__ == "__main__":
    main()
