"""Task 5 - latent GAN + adversarial world model, single images AND videos, frames at >= 1024 px.

One system, two modes (the world-model toggle):
  image mode  (world model OFF): z -> G_img -> latent -> VAE decoder -> 256 px -> SR x4 -> 1024 px image
  video mode  (world model ON):  first latent from G_img (or the latent of a given frame), then the world
              model G_wm rolls the latent forward frame by frame (stochastic, conditioned) -> decode -> SR.

Data: Inter4K (1,000 UHD clips) at 15 fps; 256 px frames for the latent models, native 4K->1024 frames
for the SR stage.  Conditioning: CLIP ViT-L/14 embedding of each clip (language-free LAFITE training),
so both modes accept text prompts at inference.

Stages (resumable): data -> vae (per-frame beta-VAE, f=8 -> 32x32x16 latents, Task 2 trainer)
-> worldgan (G_img + G_wm trained jointly with three RpGAN+R1/R2 critics; the VAE decoder fine-tuned with them)
-> sr (Task 4 trainer) -> eval (1024 px image metrics, video rollout metrics, mp4 + GIF videos, CLIP score).

Critics of the world-GAN stage:
  D_lat  single-frame latent critic  (real frame latents vs G_img outputs and world-model predictions)
  D_img  image critic                (real frames vs Dec(G_img outputs))
  D_T    temporal critic             (windows [z_{t-3..t}, z_{t+1}]: real continuation vs predicted one)
The world model also gets a decaying MSE anchor to the true future and is trained on its own
rollouts (self-forcing), so errors it makes during generation are seen and penalised in training.

Decoder fine-tuning (the default since 2 January 2027, the user's decision; Task 3's recipe): the decoder trains
with the generators against D_img, the encoder stays frozen, and a reconstruction anchor (L1 + LPIPS on posterior
samples of training frames) keeps it a decoder of the VAE's latents. Evaluations score its reconstructions of
held-out frames (rec_fid, rec_psnr) beside vae.pt's decoder's (rec_*_start), and the same generated latents decoded
by vae.pt's decoder (dec0_*); world_gan.pt carries it ("decoder") for the SR stage's VAE round trip and for
generation. img_real "decoded" with dec_ft off is the frozen-decoder stage as it was (D_img: Dec(real latents) vs
Dec(G_img outputs)), bit for bit.

Usage (Colab):
    python -m cocogoat.tasks.task5_world_gan
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cocogoat.data.inter4k import decode_clips, download_clips, make_fake_clips
from cocogoat.data.video import ClipBank, LatentClipBank
from cocogoat.losses import energy_score, haar_crps, multiscale_crps
from cocogoat.metrics.fid import frechet_distance, gaussian_stats, kid, precision_recall
from cocogoat.metrics.video import psnr
from cocogoat.models.gan2d import Discriminator, DiscriminatorConfig
from cocogoat.models.latent_gan import LatentGenerator, LatentGeneratorConfig
from cocogoat.models.sr import SRConfig, SRNet
from cocogoat.models.vae import VAEConfig, load_vae
from cocogoat.models.world import WorldModel, WorldModelConfig
from cocogoat.nn import count_params
from cocogoat.tasks.common import (
    DRIVE_ROOT,
    fresh_smoke_run,
    LOCAL_CACHE,
    apply_overrides,
    eval_judge,
    load_compatible,
    make_feature_fn,
    parse_override,
    resume_or_skip,
    rotate_old_error,
    summarize_metrics_md,
)
from cocogoat.tasks.task1_gan64 import PixelCritic
from cocogoat.tasks.task2_world import Task2Config, train_vae
from cocogoat.tasks.task3_latent_gan import LatentCritic, balance_decoder_gradients, check_decoder_options, dec_adv_at
from cocogoat.tasks.task4_hires import EVAL_PROMPTS as _FACE_PROMPTS  # noqa: F401  (kept for reference)
from cocogoat.tasks.task4_hires import Task4Config, gap_prompt_bank, perturb, train_sr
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
from cocogoat.train.adversarial import AdversarialTrainer, CriticSlot, make_adam, to_floats

SCENE_PROMPTS = [
    "a drone shot flying over a green forest",
    "ocean waves crashing on a rocky beach",
    "a busy city street at night with car lights",
    "snowy mountains under a blue sky",
    "a slow pan across a field of flowers",
    "clouds moving over a lake at sunset",
    "a waterfall in a tropical jungle",
    "people walking in a market square",
]


def scene_prompt_bank() -> list[str]:
    subjects = ["a city", "a forest", "the ocean", "mountains", "a river", "a beach", "a street", "a field",
                "a building", "people", "a car", "the sky", "a lake", "a park"]
    styles = ["a video of {}", "a drone shot of {}", "a time-lapse of {}", "a slow pan over {}", "footage of {}"]
    return [s.format(x) for s in styles for x in subjects]


def _vae_stage() -> Task2Config:
    c = Task2Config()
    # up="resize": no latent-cell seams (Colab's VAE had row seams of 1.34), and sharper at equal steps on the 64 px
    # bench (postmortem, Task 5 review, "Image quality" item 1). VAEConfig's default stays "subpixel" for
    # checkpoints saved without the field.
    c.vae = VAEConfig(channels=(64, 128, 256, 256), blocks=(1, 2, 2, 2), up="resize")
    c.vae_hours = 1.5
    # Half-side random crops (evaluation, samples and latent statistics still use whole frames): a step costs 3.5x
    # fewer FLOPs (vae_cost.py --res 128 vs 256), so the budget buys ~3.5x more steps. On the 64 px bench, 32 px
    # crops at equal FLOPs beat whole images by a wide margin (postmortem/evidence.md, "VAE crop training").
    c.vae_crop = 128
    c.vae_batch = 32
    c.vae_D = DiscriminatorConfig(channels={256: 32, 128: 64, 64: 128, 32: 256, 16: 256, 8: 256, 4: 256}, blocks=1,
                                  expansion=2.0, attn_res=(16,))
    c.vae_gamma = 5.0
    return c


@dataclass
class Task5Config:
    run_dir: str = str(DRIVE_ROOT / "runs" / "task5")
    stage: str = "all"                     # data | vae | worldgan | sr | eval | all
    local_clips: str | None = None
    max_clips: int = 0                     # 0 = all 1000
    low_res: int = 256
    stride: int = 4                        # 60 fps -> 15 fps
    frames_per_clip: int = 72
    hr_res: int = 1024
    hr_every: int = 8
    holdout_clips: int = 50
    clip_cond: str = "openai/clip-vit-large-patch14"
    clip_eval: str = "openai/clip-vit-base-patch32"
    cond_noise: float = 0.25
    vae_stage: Task2Config = field(default_factory=_vae_stage)
    # ---- world GAN ----
    G_img: LatentGeneratorConfig = field(default_factory=lambda: LatentGeneratorConfig(
        latent_channels=16, latent_size=32, cond_vector_dim=768, width=384, depth=8, heads=6, expansion=3.0,
        attn_every=2))
    wm: WorldModelConfig = field(default_factory=lambda: WorldModelConfig(
        latent_channels=16, latent_size=32, patch=2, dim=512, depth=8, heads=8, max_frames=8, cond_dim=768,
        noise_dim=16))
    D_lat: DiscriminatorConfig = field(default_factory=lambda: DiscriminatorConfig(
        resolution=32, in_channels=16, channels={32: 256, 16: 384, 8: 512, 4: 512}, blocks=2, attn_res=(16, 8),
        expansion=2.0, cond_vector_dim=768))
    D_img: DiscriminatorConfig = field(default_factory=lambda: DiscriminatorConfig(
        resolution=256, channels={256: 32, 128: 64, 64: 128, 32: 256, 16: 384, 8: 512, 4: 512},
        blocks={256: 1, 128: 1, 64: 2, 32: 2, 16: 2, 8: 2, 4: 2}, expansion=2.0, attn_res=(16,), cond_vector_dim=768))
    D_T: DiscriminatorConfig = field(default_factory=lambda: DiscriminatorConfig(
        resolution=32, in_channels=64, channels={32: 256, 16: 384, 8: 512, 4: 512}, blocks=2, attn_res=(16, 8),
        expansion=2.0, cond_vector_dim=768))
    window: int = 4                        # frames seen by D_T (window-1 context + 1 next)
    ctx: int = 4                           # real context frames for world-model training rollouts
    roll: int = 4                          # self-forcing rollout steps per training clip
    batch: int = 32
    gan_hours: float = 5.5
    lr: tuple = (2e-4, 5e-5)
    beta2: tuple = (0.9, 0.99)
    gamma_lat: tuple = (1.0, 0.1)
    gamma_img: tuple = (30.0, 3.0)
    gamma_T: tuple = (1.0, 0.1)
    mse_weight: tuple = (1.0, 0.05)        # world-model regression anchor, decays as critics take over
    # > 0: the critics' gradient on the world model's predicted frames (D_lat's and D_T's terms) is scaled down,
    # when larger, to wm_adv_cap x the norm of the anchor's gradient on the same frames, as weighted
    # (mse_weight x rollout MSE, or x wm_score's rollout term), so the critics never outweigh the anchor by more
    # than wm_adv_cap, however far mse_weight has decayed. 0 = off. In a CPU rehearsal (postmortem/bench/t5_rehearsal.py) the critics'
    # gradient was ~3x the MSE's and the temporal critic's pointed against it (cosine -0.38): the world model
    # never left "copy the last frame".
    wm_adv_cap: float = 0.0
    # The world model's anchor (weight mse_weight) on its rollout and on its context predictions. "mse" (the
    # default): the MSE of one rollout per context. Otherwise a proper scoring rule over wm_samples rollouts per
    # context (same perturbed inputs, other model noise), which the distribution of futures minimises instead of
    # their mean: "mscrps" (cocogoat.losses.multiscale_crps: the CRPS of every latent value after average pooling
    # by every power of two up to the latent grid), "energy" (energy score of whole latent frames) or "haar" (Haar
    # CRPS: cell averages plus the differences between each cell's half-size sub-cells). On the CPU bench
    # (postmortem/evidence.md, "E5", "E5b", "E5c"; 8x8 latents, no critics) the MSE anchor faded the decoded rollout
    # (3% of the real frames' brightness at t+8), "energy" less (35%), "mscrps" (72%) and "haar" (88%) not;
    # "haar", the suggested value, by a small margin over "mscrps"; none learned the motion better. The critics see
    # the first sample. The generator step rolls out wm_samples x batch contexts (about
    # wm_samples x the world model's memory and time in that step). Untested with the critics.
    wm_score: str = "mse"
    wm_samples: int = 2
    # The world model's parameters train at wm_lr_mult x the stage's lr (both ends of its cosine); the image
    # generator and the critics keep the stage's lr. 1.0 (the default) keeps opt_G as one group, as before. On the
    # CPU bench (postmortem/evidence.md, "E6"; MSE anchor, no critics) the world model fitted 16 clips only at 5x;
    # at 5x it memorised 360 clips, and with 4x the clips (1440) it did not, and its held-out error fell by a third
    # (0.68x at t+4); the default rate was not run on 1440 clips. Suggested: a Colab A/B of 5.0 against 1.0
    # (untested with the critics). Set it when a run starts: another value changes opt_G's groups, and a resumed
    # stage then archives its checkpoint and starts afresh.
    wm_lr_mult: float = 1.0
    # Decoder fine-tuning (Task 3's recipe: task3_latent_gan's module docstring; postmortem, Task 3 root cause 2 (g)).
    # img_real: D_img's reals, "decoded" (Dec of the real frames' latents) or "pixels" (the frames themselves,
    # mirrored like their latents). dec_ft (needs "pixels"): the decoder trains with the generators, the encoder
    # stays frozen. Its gradient from D_img on G_img's frames is rescaled at its last layer to dec_adv x the gradient
    # of a reconstruction anchor (L1 + dec_lpips x LPIPS on posterior samples of training frames), and the anchor's
    # gradient is added; AdamW dec_lr, betas (0.5, 0.9). dec_adv: one value (a constant) or two (a cosine from the
    # first at the start to the second at the end of the budget). On by default (the user's decision, 2 January 2027);
    # img_real "decoded" with dec_ft off: the frozen-decoder stage as it was.
    img_real: str = "pixels"
    dec_ft: bool = True
    dec_adv: tuple = (0.1,)
    dec_lr: float = 2e-5
    dec_lpips: float = 1.0
    ot_weight: tuple = (0.1, 0.01)
    ctx_noise: float = 0.05
    ema_kimg: tuple = (10.0, 200.0)
    aug_p: tuple = (0.2, 0.5)
    reg_every: int = 8
    amp: bool = True
    grad_checkpoint: bool = True           # recompute world-model / decoder activations in backward (memory)
    precompute_latents: bool = True        # encode the training frames (and mirror images) once, not every step
    # ---- SR (Task 4 trainer on Inter4K HR frames) ----
    sr: SRConfig = field(default_factory=SRConfig)
    sr_hours: float = 2.0
    # fraction of each SR batch whose low-res input is the VAE round trip of the frame (avg-pool to low_res,
    # encode, decode) instead of degrade() of it. At generation the SR meets the decoder's own errors (lost fine
    # texture, seams on its 8 px latent cells); degrade() makes a mild blur (sigma <= 1.2 px at 1024 px, i.e.
    # <= 0.3 px at 256 px) and noise. Experimental (no A/B yet). The SR validation scores these inputs either way
    # (psnr/lpips_sr_mapped vs *_bicubic_mapped), so a run with 0 measures the gap.
    sr_mapped_prob: float = 0.0
    # a second SR arm in the same run folder (e.g. an A/B of sr_mapped_prob): with a tag, the SR stage trains in
    # sr_<tag>/ and the final evaluation writes to eval_<tag>/; the VAE and world GAN are shared
    sr_tag: str = ""
    # ---- eval / cadence ----
    eval_images: int = 5000
    eval_videos: int = 48
    video_frames: int = 24                 # length of generated videos in the final evaluation
    eval_horizon: int = 8                  # frames the world model generates in periodic evaluations
    eval_clips: int = 256                  # held-out clips for those evaluations (capped by memory)
    fps: int = 15
    log_every: int = 50
    sample_minutes: float = 20.0
    eval_minutes: float = 60.0
    ckpt_minutes: float = 20.0
    metrics: str = "inception"
    seed: int = 0
    device: str | None = None
    smoke: bool = False
    force: bool = False
    max_steps: int = 0


def smoke_config(cfg: Task5Config) -> Task5Config:
    from cocogoat.tasks import task2_world

    cfg.smoke = True
    cfg.low_res, cfg.hr_res, cfg.frames_per_clip, cfg.hr_every, cfg.holdout_clips = 64, 128, 12, 4, 1
    cfg.vae_stage = task2_world.smoke_config(Task2Config())
    cfg.vae_stage.max_steps = 4
    cfg.vae_stage.vae.up = _vae_stage().vae.up  # the full run's up-sampler
    cfg.vae_stage.vae_crop = _vae_stage().vae_crop * cfg.low_res // Task5Config().low_res  # and its crop ratio
    cfg.G_img = LatentGeneratorConfig(latent_channels=16, latent_size=8, z_global_dim=8, w_dim=16, cond_dim=8,
                                      cond_vector_dim=768, width=16, depth=1, heads=2, expansion=2.0)
    cfg.wm = WorldModelConfig(latent_channels=16, latent_size=8, patch=1, dim=16, depth=1, heads=2, max_frames=8,
                              cond_dim=768, noise_dim=4)
    small = dict(blocks=1, expansion=2.0, heads=2, cond_vector_dim=768)
    cfg.D_lat = DiscriminatorConfig(resolution=8, in_channels=16, channels={8: 16, 4: 16}, attn_res=(8,), **small)
    cfg.D_img = DiscriminatorConfig(resolution=64, channels={64: 16, 32: 16, 16: 16, 8: 16, 4: 16}, attn_res=(8,),
                                    **small)
    cfg.D_T = DiscriminatorConfig(resolution=8, in_channels=64, channels={8: 16, 4: 16}, attn_res=(8,), **small)
    cfg.sr = SRConfig(channels=16, blocks=1, hr_channels=8, hr_blocks=1)
    cfg.batch, cfg.max_steps = 2, 3
    cfg.log_every = 1
    cfg.sample_minutes = cfg.eval_minutes = cfg.ckpt_minutes = 0.0
    cfg.eval_images, cfg.eval_videos, cfg.video_frames = 8, 2, 6
    cfg.metrics = "random"
    cfg.amp = False
    return cfg


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------

class _Rows:
    """Rows `idx` of an (N, ...) array, read on demand: a memory map stays on disk until indexed. A slice is another
    view and reads nothing, so chunked readers (LatentClipBank, to_device_nchw) copy one chunk at a time; an index
    array, an int or np.asarray(view) reads those rows."""

    def __init__(self, arr, idx: np.ndarray):
        self.arr, self.idx = arr, np.asarray(idx)

    @property
    def shape(self) -> tuple:
        return (len(self.idx),) + tuple(self.arr.shape[1:])

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k):
        if isinstance(k, slice):
            return _Rows(self.arr, self.idx[k])
        return np.asarray(self.arr[self.idx[k]])

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        a = np.asarray(self.arr[self.idx])
        return a if dtype is None else a.astype(dtype)


def slide_rollout(g_wm, ctx_z: torch.Tensor, steps: int, c: torch.Tensor | None,
                  noise: torch.Tensor | None = None) -> torch.Tensor:
    """Autoregressive prediction of ``steps`` latents, re-running the model on the last max_frames frames (a sliding
    window, so any length). Frame j's noise tokens are ``noise[:, j]`` in every window it appears in: one draw per
    frame (made here when ``noise`` is None), as in the key/value-cached training rollout, which draws each frame's
    noise once and keeps it. Re-drawing the past frames' noise at every step, as the evaluation and generation
    loops did, would hand the model a past whose noise no longer matches the frames it produced.
    The EMA memory is left to forward(), so each window's memory starts at the window's first frame: as in
    training, where every clip fits max_frames (WorldModel.rollout instead carries the whole history's memory,
    a state this model never trains on)."""
    w = g_wm.cfg.max_frames
    if noise is None and g_wm.cfg.noise_dim:
        noise = torch.randn(ctx_z.shape[0], ctx_z.shape[1] + steps - 1, g_wm.n_tokens, g_wm.cfg.noise_dim,
                            device=ctx_z.device)
    seq, preds = ctx_z, []
    for _ in range(steps):
        s = max(0, seq.shape[1] - w)
        nxt = g_wm(seq[:, s:], c, noise=None if noise is None else noise[:, s:seq.shape[1]])[:, -1:].float()
        preds.append(nxt)
        seq = torch.cat([seq, nxt], dim=1)
    return torch.cat(preds, dim=1)


def fixed_train_latents(bank, length: int, n: int, encode=None, seed: int = 1) -> torch.Tensor | None:
    """(n', length, C, h, w) float32 latents of up to ``n`` distinct training clips (n' = min(n, clips available)),
    the same in every session: drawn with their own generator, so the training stream is not touched, and without
    mirror images. ``bank``: a LatentClipBank, or a ClipBank of pixel frames with ``encode`` ((B,T,3,H,W) ->
    (B,T,C,h,w) latents), applied 16 clips at a time. None when no clip of ``length`` frames exists."""
    starts = bank.valid_starts(length)
    if len(starts) == 0:
        return None
    g = torch.Generator().manual_seed(seed)
    sel = starts.cpu()[torch.randperm(len(starts), generator=g)[:n]].to(starts.device)
    idx = sel[:, None] + torch.arange(length, device=starts.device)[None]
    if encode is None:
        return bank.z[idx, 0].float()
    return torch.cat([encode(bank.to_float(bank.frames[idx[i:i + 16]])) for i in range(0, len(idx), 16)]).float()


def fit_shrink(z: torch.Tensor, ctx: int) -> torch.Tensor:
    """(H,) least-squares factors alpha_k for predicting frame ctx - 1 + k of each clip as alpha_k x its last
    context frame, from ``z`` (N, ctx + H, C, h, w): latents of TRAINING clips (fixed_train_latents)."""
    last, y = z[:, ctx - 1:ctx].float(), z[:, ctx:].float()
    return (last * y).sum(dim=(0, 2, 3, 4)) / last.square().sum().clamp_min(1e-12)


def latent_baselines(preds: torch.Tensor, gt: torch.Tensor, last: torch.Tensor, alpha: torch.Tensor) -> dict:
    """Per-horizon diagnostics (lists of H floats) for a world model's latent predictions.

    The latents are normalised (mean 0, variance ~1), so predicting the mean latent (zeros) scores ~1 at every
    horizon, below copying the last frame once copy's error passes 1, and the shrunken copy alpha_k x last beats
    copying at every horizon. Both render as fading frames: the Task 5 rehearsal's capped arm beat copy that way
    while its predicted digits faded to black (its decoder renders 0.8 x a latent at 7.5% of its brightness). So
    "below copy" does not show learned motion; below the shrunken copy with an energy ratio near 1 does.
    zero_latent_mse: the zeros prediction; shrunk_copy_latent_mse: alpha_k x last (``alpha`` from fit_shrink);
    wm_latent_energy: E[preds^2] / E[gt^2] (1 keeps the real frames' energy, alpha^2 for the shrunken copy, 0 for
    the mean). ``preds``, ``gt``: (B, H, C, h, w); ``last``: (B, 1, C, h, w); ``alpha``: (H,)."""
    dims = (0, 2, 3, 4)
    gt = gt.float()
    e_gt = gt.square().mean(dim=dims)
    shrunk = alpha.to(gt.device).float().view(1, -1, 1, 1, 1) * last.float()
    return {"zero_latent_mse": e_gt.tolist(),
            "shrunk_copy_latent_mse": (shrunk - gt).square().mean(dim=dims).tolist(),
            "wm_latent_energy": (preds.float().square().mean(dim=dims) / e_gt.clamp_min(1e-12)).tolist()}


def context_mse(extra: dict) -> torch.Tensor:
    """MSE of the world model's teacher-forced predictions inside the real context (outputs 0..ctx-2).

    A generated video starts from ONE frame (generate()), so these outputs make its first ctx-1 predictions,
    and the self-forcing rollout (outputs ctx-1 onwards) never supervises them."""
    if extra["ctx_preds"].shape[1] == 0:
        return extra["preds"].new_zeros(())
    return (extra["ctx_preds"] - extra["ctx_target"]).square().mean()


WM_SCORES = ("mse", "energy", "mscrps", "haar")


def score_scales(size: int) -> tuple[int, ...]:
    """Pooling sizes for wm_score: every power of two that divides the latent grid's size, up to the whole grid
    (8 -> 1, 2, 4, 8, as on the CPU bench; 32 -> 1, ..., 32)."""
    return tuple(2 ** i for i in range(size.bit_length()) if size % 2 ** i == 0)


def score_anchor(kind: str, samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """wm_score's anchor on one set of predictions: samples (m, B, T, C, h, w) from m rollouts of the same
    contexts, target (B, T, C, h, w). 0 when T = 0 (a one-frame context has no teacher-forced predictions)."""
    if target.shape[1] == 0:
        return samples.new_zeros(())
    if kind == "energy":
        return energy_score(samples, target, 3)
    scales = score_scales(math.gcd(target.shape[-2], target.shape[-1]))
    return (multiscale_crps if kind == "mscrps" else haar_crps)(samples, target, scales)


class GradScale(torch.autograd.Function):
    """Identity in the forward pass; the backward pass multiplies the gradient by holder["s"], read at backward
    time, so the scale can be set after the loss is built (cap_adversarial_scale)."""

    @staticmethod
    def forward(ctx, x, holder):
        ctx.holder = holder
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.holder["s"], None


def cap_adversarial_scale(adv: torch.Tensor, preds_adv: torch.Tensor, mse: torch.Tensor, preds: torch.Tensor,
                          cap: float, holder: dict) -> float:
    """Set holder["s"] so that the adversarial gradient that reaches the world model through preds_adv (the
    GradScale view of preds that the critics see) has at most cap x the norm of the MSE gradient on preds.
    Both gradients are taken at the predicted frames: the adversarial one back through the critics only, the MSE
    one directly. The VAE stage balances its critic the same way, at its decoder's last layer (VQGAN)."""
    holder["s"] = 1.0
    d_adv = torch.autograd.grad(adv, preds_adv, retain_graph=True)[0]
    d_mse = torch.autograd.grad(mse, preds, retain_graph=True)[0]
    holder["s"] = float((cap * d_mse.norm() / (d_adv.norm() + 1e-12)).clamp(max=1.0))
    return holder["s"]


def prepare_data(cfg: Task5Config, rd: RunDir, device):
    cache = LOCAL_CACHE / "inter4k"
    if cfg.local_clips:
        clips = sorted(Path(cfg.local_clips).glob("*.mp4"))
    else:
        t0 = time.time()
        clips = download_clips(cache, cfg.max_clips or None)
        rd.print(f"downloaded {len(clips)} clips in {(time.time() - t0) / 60:.1f} min")
    t0 = time.time()
    low, seg, hr, hr_clip = decode_clips(clips, cache / "decoded", cfg.low_res, cfg.stride, cfg.frames_per_clip,
                                         cfg.hr_res, cfg.hr_every)
    n_clips = int(seg.max()) + 1
    rd.print(f"decoded {n_clips} clips: low {low.shape}, hr {hr.shape} in {(time.time() - t0) / 60:.1f} min")
    emb_path, gap_path = rd.path / "clip_emb.npy", rd.path / "clip_gap.npz"
    if emb_path.exists() and gap_path.exists() and np.load(emb_path).shape[0] == n_clips:
        emb = np.load(emb_path).astype(np.float32)
        with np.load(gap_path) as z:
            gap = {"mu_img": z["mu_img"], "mu_txt": z["mu_txt"]}
        return low, seg, hr, hr_clip, emb, gap
    mid = np.arange(n_clips) * cfg.frames_per_clip + cfg.frames_per_clip // 2
    if cfg.smoke:
        emb = np.random.default_rng(0).normal(size=(n_clips, 768)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        gap = {"mu_img": emb.mean(0), "mu_txt": np.zeros(768, np.float32)}
    else:
        from cocogoat.models.pretrained import CLIPEncoder

        enc = CLIPEncoder(cfg.clip_cond, device)
        out = []
        for i in range(0, n_clips, 256):
            x = torch.from_numpy(np.ascontiguousarray(low[mid[i:i + 256]])).to(device).permute(0, 3, 1, 2)
            out.append(enc.encode_images(x.float() / 127.5 - 1).cpu())
        emb = torch.cat(out).numpy().astype(np.float32)
        gap = {"mu_img": emb.mean(0), "mu_txt": enc.encode_text(scene_prompt_bank() + gap_prompt_bank()[:0])
               .mean(0).cpu().numpy()}
        del enc
        torch.cuda.empty_cache()
    np.save(emb_path, emb)
    np.savez(gap_path, **gap)
    return low, seg, hr, hr_clip, emb, gap


# --------------------------------------------------------------------------------------
# world-GAN stage
# --------------------------------------------------------------------------------------

class WindowCritic(LatentCritic):
    """Temporal critic: input = window of latent frames stacked along channels."""

    keys = ("win",)

    def encode(self, sample):
        return {"win": sample["win"]}

    def head(self, enc, cond):
        net = self.D_fast if (self.fast and self.D_fast is not None) else self.D
        return net(enc["win"], cond)


def train_worldgan(cfg: Task5Config, vae_path: Path, low, seg, emb, device, run_dir: Path) -> Path:
    check_decoder_options(cfg)
    if cfg.wm_score not in WM_SCORES:
        raise ValueError(f"wm_score must be one of {WM_SCORES}, not {cfg.wm_score!r}")
    if cfg.wm_score != "mse" and cfg.wm_samples < 2:
        raise ValueError("a scoring-rule anchor (wm_score) needs wm_samples >= 2 rollouts per context")
    if not cfg.wm_lr_mult > 0:
        raise ValueError(f"wm_lr_mult must be positive, not {cfg.wm_lr_mult!r}")
    rd = RunDir(run_dir, config=cfg)
    out_path = run_dir / "world_gan.pt"
    with rd.capture_errors():
        if resume_or_skip(rd, cfg.gan_hours, cfg.force) and out_path.exists():
            return out_path
        vae = load_vae(str(vae_path), device).requires_grad_(False).eval()
        lc, ls = vae.cfg.latent_channels, cfg.low_res // vae.cfg.downsample
        n_clips = int(seg.max()) + 1
        train_clips = n_clips - cfg.holdout_clips
        train_mask = seg < train_clips
        train_idx = np.flatnonzero(train_mask)
        train_rows = _Rows(low, train_idx)  # pixel frames from the (memory-mapped) array: the bank may hold latents
        pixels = cfg.img_real == "pixels"
        if cfg.precompute_latents:
            # The VAE is frozen and encode() returns posterior means, so each training latent can be computed once
            # (and once for its mirror image, the x-flip). This takes the encoder out of the training step (2 x B x
            # T frames per step: ~27% of its FLOPs once the rollout is KV-cached) and keeps latents on the device
            # instead of uint8 frames (950 x 72 frames at 256 px: 13.4 GB of frames, 4.5 GB of fp16 latents).
            t0 = time.time()
            with autocast(device, cfg.amp):
                bank = LatentClipBank(_Rows(low, train_idx), seg[train_mask], vae.encode_normalized, device)
            rd.print(f"encoded {len(bank)} training frames (+ mirror images) in {time.time() - t0:.0f} s: "
                     f"{bank.nbytes() / 2**30:.2f} GB of latents")
        else:
            bank = ClipBank(np.asarray(low[train_mask]), seg[train_mask], device)
        test = ClipBank(np.asarray(low[~train_mask]), seg[~train_mask], device)
        emb_t = torch.from_numpy(emb).to(device)
        T = cfg.ctx + cfg.roll

        cfg.G_img.latent_channels, cfg.G_img.latent_size = lc, ls
        cfg.wm.latent_channels, cfg.wm.latent_size = lc, ls
        # Training rollouts give the world model at most T - 1 frames (ctx real + roll - 1 generated), so only
        # temporal positions 0..T-2 are ever trained. max_frames = T - 1 keeps long generations (generate():
        # window of max_frames frames) on those positions instead of an untrained pos_t row.
        cfg.wm.max_frames = T - 1
        cfg.D_lat.resolution, cfg.D_lat.in_channels = ls, lc
        cfg.D_T.resolution, cfg.D_T.in_channels = ls, lc * cfg.window
        cfg.D_img.resolution = cfg.low_res
        G_img = LatentGenerator(cfg.G_img).to(device)
        G_wm = WorldModel(cfg.wm).to(device)
        D_lat, D_img, D_T = Discriminator(cfg.D_lat).to(device), Discriminator(cfg.D_img).to(device), \
            Discriminator(cfg.D_T).to(device)
        E_img, E_wm = EMA(G_img), EMA(G_wm)
        # Saved activations per clip in bf16 (CPU meter): 0.43 GB with checkpointing, 1.68 GB without (~54 GB at
        # batch 32; before the KV-cached rollout it was 3.1 GB, 100 GB at batch 32, and ran out of memory).
        G_wm.grad_checkpoint = vae.decoder.grad_checkpoint = cfg.grad_checkpoint
        rd.print(f"G_img {count_params(G_img) / 1e6:.1f}M, G_wm {count_params(G_wm) / 1e6:.1f}M, D_lat "
                 f"{count_params(D_lat) / 1e6:.1f}M, D_img {count_params(D_img) / 1e6:.1f}M, D_T "
                 f"{count_params(D_T) / 1e6:.1f}M; latents {lc}x{ls}x{ls}; train clips {train_clips}")
        # wm_lr_mult: the world model's parameters in a second group, whose lr the schedule below multiplies
        g_params = list(G_img.parameters()) + list(G_wm.parameters()) if cfg.wm_lr_mult == 1.0 else \
            [{"params": list(G_img.parameters())}, {"params": list(G_wm.parameters())}]
        opt_G = make_adam(g_params, cfg.lr[0], cfg.beta2[0])
        opts = {k: make_adam(m.parameters(), cfg.lr[0], cfg.beta2[0]) for k, m in
                (("lat", D_lat), ("img", D_img), ("T", D_T))}
        c_lat = LatentCritic(D_lat, "translation", cfg.aug_p[0])
        c_img = PixelCritic(D_img, "color,translation,cutout", cfg.aug_p[0])
        c_T = WindowCritic(D_T, "", 0.0)
        slots = [CriticSlot("lat", c_lat, opts["lat"], gamma=cfg.gamma_lat[0]),
                 CriticSlot("img", c_img, opts["img"], gamma=cfg.gamma_img[0]),
                 CriticSlot("T", c_T, opts["T"], gamma=cfg.gamma_T[0])]
        trainer = AdversarialTrainer(slots, device, amp=cfg.amp, reg_every=cfg.reg_every)

        opt_dec = lpips = None
        if cfg.dec_ft:
            from cocogoat.losses.perceptual import PerceptualLoss

            vae.decoder.requires_grad_(True)
            opt_dec = torch.optim.AdamW(vae.decoder.parameters(), lr=cfg.dec_lr, betas=(0.5, 0.9), weight_decay=0.0)
            # LPIPS from its own seed: random weights (CPU tests) are then the same in every session, so a resumed
            # run trains on the same loss (they are not in the checkpoint), and the training stream is untouched
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                lpips = PerceptualLoss(device, random_weights=cfg.metrics == "random")

        step, nimg, elapsed, best = 0, 0, 0.0, float("inf")
        st = rd.load_checkpoint()
        # vae.pt's decoder stays the reference of rec_*_start whenever the decoder in use may differ from it
        vae0 = copy.deepcopy(vae).requires_grad_(False) if cfg.dec_ft or (st and "decoder" in st) else vae
        modules = {"G_img": G_img, "G_wm": G_wm, "D_lat": D_lat, "D_img": D_img, "D_T": D_T, "E_img": E_img,
                   "E_wm": E_wm, "opt_G": opt_G, "opt_lat": opts["lat"], "opt_img": opts["img"], "opt_T": opts["T"]}
        if st and "decoder" in st:  # the decoder these generators trained with, even if dec_ft is now off
            modules["decoder"] = vae.decoder
            if opt_dec is not None and "opt_dec" in st:
                modules["opt_dec"] = opt_dec
        resumed = load_compatible(rd, modules, st)
        if resumed:
            step, nimg, elapsed, best = st["step"], st["nimg"], st["elapsed"], st.get("best", best)
            set_rng_state(st["rng"])
            rd.print(f"resumed world-GAN at step {step}"
                     + (" with the fine-tuned decoder it trained with" if "decoder" in modules else ""))
        tuned = cfg.dec_ft or (resumed and "decoder" in modules)  # the decoder in use may differ from vae.pt's
        if not tuned:
            vae0 = vae

        def decoder_state() -> dict:
            return {"decoder": vae.decoder.state_dict()} if tuned else {}

        # Without gradients, encode_normalized / decode_normalized split their frames into passes by pixel count
        # (vae.BULK_PIXELS: 32 frames per pass at 256 px), so these calls may take any number of frames.
        def encode(clips):  # (B,T,3,H,W) -> (B,T,C,h,w) normalised latents (posterior means)
            b, t = clips.shape[:2]
            with torch.no_grad(), autocast(device, cfg.amp):
                z = vae.encode_normalized(clips.flatten(0, 1))
            return z.float().view(b, t, lc, ls, ls)

        def decode(z):  # training decodes: one pass (the generated frames need gradients)
            return vae.decode_normalized(z)

        @torch.no_grad()
        def decode_nograd(z, model=None):  # evaluation and samples: frames in [-1, 1], fp32 (model: vae if None)
            with autocast(device, cfg.amp):
                return (vae if model is None else model).decode_normalized(z).float().clamp(-1, 1)

        def clip_cond(starts_seg: torch.Tensor, perturbed: bool = True):
            c = emb_t[starts_seg]
            return perturb(c, cfg.cond_noise) if perturbed else F.normalize(c, dim=-1)

        def sample_clips(b):  # -> clips, segment ids, (b, T) indices of their frames in the bank, mirrored (b,)
            if cfg.precompute_latents:  # same random draws as below: same clips and flips, already encoded
                return bank.sample_clips(b, T, return_index=True)
            starts = bank.valid_starts(T)
            pick = starts[torch.randint(len(starts), (b,), device=device)]
            idx = pick[:, None] + torch.arange(T, device=device)[None]
            x = bank.to_float(bank.frames[idx])
            flip = torch.rand(b, device=device) < 0.5
            x = torch.where(flip[:, None, None, None, None], x.flip(4), x)
            return x, bank.seg[pick], idx, flip

        def frame_pixels(k, flip):  # training frames k (bank indices) in [-1, 1], mirrored where flip
            if cfg.precompute_latents:  # the bank holds latents: read the frames from the array
                x = torch.from_numpy(train_rows[k.cpu().numpy()]).to(device).permute(0, 3, 1, 2)
            else:
                x = bank.frames[k]
            x = ClipBank.to_float(x)
            return torch.where(flip[:, None, None, None], x.flip(3), x)

        def rollout(g_wm, ctx_z, steps, c, return_context=False):
            if ctx_z.shape[1] + steps - 1 <= cfg.wm.max_frames:  # training rollouts: no sliding, so a key/value
                # cache gives the same predictions with ctx+roll-1 frame-passes instead of roll*ctx+roll(roll-1)/2
                preds, ctx_preds = g_wm.rollout_cached(ctx_z, steps, c, return_context=True)
                seq = torch.cat([ctx_z, preds.float()], dim=1)
                return (preds.float(), seq, ctx_preds.float()) if return_context else (preds.float(), seq)
            assert not return_context, "context predictions need the cached (non-sliding) rollout"
            preds = slide_rollout(g_wm, ctx_z, steps, c)  # evaluation horizons past the window
            return preds, torch.cat([ctx_z, preds], dim=1)

        def windows(seq):  # (B,T,C,h,w) -> (B*roll, window*C, h, w) for windows ending at predicted positions
            w = cfg.window
            outs = [seq[:, k - w + 1:k + 1].flatten(1, 2) for k in range(cfg.ctx, T)]
            return torch.stack(outs, 1).flatten(0, 1)

        adv_scale = {"s": 1.0}  # GradScale factor of the critics' gradient on the predicted frames (wm_adv_cap)

        def make_batch(g_img, g_wm, with_grad: bool):
            x, segs, frame_idx, flip = sample_clips(cfg.batch)
            z = x if cfg.precompute_latents else encode(x)
            c = clip_cond(segs)
            ctx_z = z[:, :cfg.ctx] + cfg.ctx_noise * torch.randn_like(z[:, :cfg.ctx])
            ctxm = torch.enable_grad() if with_grad else torch.no_grad()
            noise = torch.randn(cfg.batch, lc, ls, ls, device=device)
            m = cfg.wm_samples if with_grad and cfg.wm_score != "mse" else 1  # the critics' step needs one
            samples = ctx_samples = None
            with ctxm, autocast(device, cfg.amp):
                zi = g_img(noise, torch.randn(cfg.batch, cfg.G_img.z_global_dim, device=device), c).float()
                # Videos start from ONE frame (generate()), so the outputs at positions 0..ctx-2 make the first
                # predictions of every generated video; the rollout alone never supervises them. The context
                # pass computes them anyway: they get the anchor below (teacher-forced, as in Task 2).
                if m == 1:
                    preds, seq, ctx_preds = rollout(g_wm, ctx_z, cfg.roll, c, return_context=True)
                else:  # wm_score: m rollouts of each context, same (perturbed) inputs, other model noise
                    out, _, ctx_out = rollout(g_wm, ctx_z.repeat(m, 1, 1, 1, 1), cfg.roll, c.repeat(m, 1),
                                              return_context=True)
                    parts = out.unflatten(0, (m, cfg.batch)).unbind(0)
                    preds, samples = parts[0], torch.stack(parts)  # preds (the critics') stays in the score's graph
                    ctx_samples = ctx_out.unflatten(0, (m, cfg.batch))
                    ctx_preds = ctx_samples[0]
                xi = decode(zi).float()
            real_seq = torch.cat([z[:, :cfg.ctx], z[:, cfg.ctx:]], dim=1)
            j = torch.randint(T, (cfg.batch,), device=device)
            real_frames = z[torch.arange(cfg.batch, device=device), j]
            jp = torch.randint(cfg.roll, (cfg.batch,), device=device)
            preds_adv = GradScale.apply(preds, adv_scale) if with_grad and cfg.wm_adv_cap > 0 else preds
            pred_frames = preds_adv[torch.arange(cfg.batch, device=device), jp]
            if pixels:  # the image critic's reals: the same frames themselves, mirrored like their latents
                x_real = frame_pixels(frame_idx[torch.arange(cfg.batch, device=device), j], flip)
            else:
                with torch.no_grad(), autocast(device, cfg.amp):
                    x_real = decode(real_frames).float()
            fake_seq = torch.cat([z[:, :cfg.ctx], preds_adv], dim=1)
            real = {"lat": torch.cat([real_frames, z[torch.arange(cfg.batch, device=device), cfg.ctx + jp]]),
                    "img": x_real, "win": windows(real_seq)}
            fake = {"lat": torch.cat([zi, pred_frames]), "img": xi, "win": windows(fake_seq)}
            cond = {"lat": torch.cat([c, c]), "img": c, "T": c.repeat_interleave(cfg.roll, 0)}
            extra = {"preds": preds, "target": z[:, cfg.ctx:], "ctx_preds": ctx_preds, "ctx_target": z[:, 1:cfg.ctx],
                     "zi": zi, "noise": noise, "preds_adv": preds_adv, "samples": samples, "ctx_samples": ctx_samples}
            return real, fake, cond, extra

        H = cfg.eval_horizon
        n_avail = len(test.valid_starts(cfg.ctx + H))
        n_hold = max(1, min(cfg.eval_clips, n_avail, 3072 // (cfg.ctx + H)))  # <= ~3k frames (2.4 GB at 256 px)
        holdout = test.fixed_clips(n_hold, cfg.ctx + H, seed=0) if n_avail else None
        if holdout is None:
            rd.print(f"no held-out clip has {cfg.ctx + H} frames: world-model rollout evaluation skipped")
        holdout_seg = None
        if holdout is not None:
            starts = test.valid_starts(cfg.ctx + H).cpu()
            g = torch.Generator().manual_seed(0)
            sel = starts[torch.randperm(len(starts), generator=g)[:holdout.shape[0]]]
            holdout_seg = test.seg[sel.to(device)]
        feat = make_feature_fn(cfg.metrics, device)
        real_feats = {}

        def real_frame_feats(n=5000):
            if "f" not in real_feats:
                # FD reference frames from their own seed: the same frames in every session. Drawn from the training
                # stream at each session's first evaluation, they changed with every resume and shifted the batches
                # drawn after it.
                idx = torch.randint(len(bank), (n,), generator=torch.Generator().manual_seed(0))
                fs = [feat(ClipBank.to_float(torch.from_numpy(train_rows[idx[i:i + 250].cpu().numpy()]).to(device)
                                             .permute(0, 3, 1, 2))).cpu().numpy() for i in range(0, n, 250)]
                real_feats["f"] = np.concatenate(fs)
            return real_feats["f"]

        shrink = {}

        def shrink_alpha():  # fitted once per session on fixed training clips (no draw from the training stream)
            if "alpha" not in shrink:
                zt = fixed_train_latents(bank, cfg.ctx + H, 128, None if cfg.precompute_latents else encode)
                shrink["alpha"] = None if zt is None else fit_shrink(zt, cfg.ctx)
            return shrink["alpha"]

        rec_ref = {}

        @torch.no_grad()
        def rec_metrics(model) -> dict:
            """A decoder's reconstructions (posterior means) of held-out frames, the first 2000 (the VAE stage's
            evaluation frames): FD vs the frames (features as image_fid_256's) and PSNR."""
            n = min(len(test), 2000)
            if "z" not in rec_ref:  # the frozen encoder's latents and the frames' features, once per session
                zs, fs = [], []
                for i in range(0, n, 250):
                    x = ClipBank.to_float(test.frames[i:min(i + 250, n)])
                    with autocast(device, cfg.amp):
                        zs.append(vae.encode_normalized(x).float())
                    fs.append(feat(x).cpu().numpy())
                rec_ref.update(z=torch.cat(zs), stats=gaussian_stats(np.concatenate(fs)))
            ps, fs = [], []
            for i in range(0, n, 250):
                x = ClipBank.to_float(test.frames[i:min(i + 250, n)])
                with autocast(device, cfg.amp):
                    r = model.decode_normalized(rec_ref["z"][i:i + 250]).float().clamp(-1, 1)
                ps.append(psnr(r, x))
                fs.append(feat(r).cpu().numpy())
            return {"rec_fid": frechet_distance(*rec_ref["stats"], *gaussian_stats(np.concatenate(fs))),
                    "rec_psnr": float(torch.cat(ps).mean())}

        @torch.no_grad()
        def evaluate(tag):
            nonlocal best
            G_img_e, G_wm_e = E_img.model, E_wm.model
            m = {}
            n = min(cfg.eval_images, 5000)
            fs, fs0 = [], []
            for i in range(0, n, 250):
                b = min(250, n - i)
                c = F.normalize(emb_t[torch.randint(len(emb_t), (b,), device=device)], dim=-1)
                with autocast(device, cfg.amp):
                    zi = G_img_e(torch.randn(b, lc, ls, ls, device=device),
                                 torch.randn(b, cfg.G_img.z_global_dim, device=device), c)
                fs.append(feat(decode_nograd(zi)).cpu().numpy())
                if tuned:  # the same latents through vae.pt's decoder (dec0_*; the Task 3 bench's decoder swap)
                    fs0.append(feat(decode_nograd(zi, vae0)).cpu().numpy())
            fs = np.concatenate(fs)
            rf = real_frame_feats()
            mu, s = gaussian_stats(rf)
            m["image_fid_256"] = frechet_distance(mu, s, *gaussian_stats(fs))
            m["image_kid_256_x1000"] = kid(rf, fs, subset_size=min(1000, len(fs)))[0] * 1000
            if tuned:
                fs0 = np.concatenate(fs0)
                m["dec0_image_fid_256"] = frechet_distance(mu, s, *gaussian_stats(fs0))
                m["dec0_image_kid_256_x1000"] = kid(rf, fs0, subset_size=min(1000, len(fs0)))[0] * 1000
            if holdout is not None:
                z = encode(holdout)
                c = clip_cond(holdout_seg, perturbed=False)
                with autocast(device, cfg.amp):
                    preds, _ = rollout(G_wm_e, z[:, :cfg.ctx], H, c)
                gt = z[:, cfg.ctx:]
                copy = z[:, cfg.ctx - 1:cfg.ctx].expand_as(gt)
                m["wm_latent_mse"] = (preds - gt).square().mean(dim=(0, 2, 3, 4)).tolist()
                m["copy_latent_mse"] = (copy - gt).square().mean(dim=(0, 2, 3, 4)).tolist()
                alpha = shrink_alpha()
                if alpha is not None:  # baselines that latent MSE flatters, and the energy ratio (latent_baselines)
                    m.update(latent_baselines(preds, gt, z[:, cfg.ctx - 1:cfg.ctx], alpha))
                    m[f"wm_latent_energy_t{H}"] = m["wm_latent_energy"][-1]
                xp, xg = decode_nograd(preds[:, -1]), decode_nograd(gt[:, -1])
                m[f"wm_psnr_t{H}_vs_decoded_gt"] = float(psnr(xp, xg).mean())
                pf = feat(xp).cpu().numpy()
                m[f"wm_frame_kid_t{H}_x1000"] = kid(rf, pf, subset_size=min(1000, len(pf)))[0] * 1000
                if tuned:  # the same predicted latents through vae.pt's decoder
                    pf0 = feat(decode_nograd(preds[:, -1], vae0)).cpu().numpy()
                    m[f"dec0_wm_frame_kid_t{H}_x1000"] = kid(rf, pf0, subset_size=min(1000, len(pf0)))[0] * 1000
                nr = min(4, preds.shape[0])
                pd = decode_nograd(preds[:nr].flatten(0, 1)).view(nr, H, 3, cfg.low_res, cfg.low_res)
                rows = []
                for r in range(nr):  # per clip: real context + real future, then real context + predicted future
                    rows += [torch.cat([holdout[r, :cfg.ctx], holdout[r, cfg.ctx:]]),
                             torch.cat([holdout[r, :cfg.ctx], pd[r]])]
                save_grid(torch.cat(rows), rd.path / "samples" / f"rollout_{tag}.png", nrow=cfg.ctx + H, max_side=8192)
            if tuned and len(test):  # the decoder in use on held-out frames, beside vae.pt's (rec_*_start, once)
                if "start" not in rec_ref:
                    rec_ref["start"] = {f"{k}_start": v for k, v in rec_metrics(vae0).items()}
                m.update(rec_metrics(vae))
                m.update(rec_ref["start"])
            m.update(step=step, kimg=nimg / 1000, hours=clock.now() / 3600, tag=tag)
            rd.log_metrics(kind="eval", **m)
            rd.print(f"[world-gan eval {tag}] " + " ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items() if not isinstance(v, list)))
            if m["image_fid_256"] < best:
                best = m["image_fid_256"]
            return m

        def checkpoint():
            rd.save_checkpoint({"G_img": G_img.state_dict(), "G_wm": G_wm.state_dict(), "D_lat": D_lat.state_dict(),
                                "D_img": D_img.state_dict(), "D_T": D_T.state_dict(), "E_img": E_img.state_dict(),
                                "E_wm": E_wm.state_dict(), "opt_G": opt_G.state_dict(),
                                "opt_lat": opts["lat"].state_dict(), "opt_img": opts["img"].state_dict(),
                                "opt_T": opts["T"].state_dict(), "step": step, "nimg": nimg, "elapsed": clock.now(),
                                "best": best, "rng": rng_state(), **decoder_state(),
                                **({"opt_dec": opt_dec.state_dict()} if opt_dec is not None else {})})

        def decoder_step(ratio: float) -> dict:
            """The decoder's adversarial gradient (already in .grad, from D_img on G_img's frames) rescaled to ratio x
            the anchor's at its last layer, plus the anchor's: L1 + LPIPS on posterior samples of training frames."""
            k = torch.randint(len(bank), (cfg.batch,), device=device)
            x = frame_pixels(k, torch.rand(cfg.batch, device=device) < 0.5)
            with autocast(device, cfg.amp):
                x_rec = decode(vae.encode_normalized(x, sample=True)).float()
            rec = (x_rec - x).abs().mean() + cfg.dec_lpips * lpips(x_rec, x)
            w = balance_decoder_gradients(vae.decoder, vae.decoder.out.weight, rec, ratio)
            torch.nn.utils.clip_grad_norm_(vae.decoder.parameters(), 1.0)
            opt_dec.step()
            return {"dec_rec": rec.detach(), "dec_w": w, "dec_adv": ratio}

        budget = cfg.gan_hours * 3600
        clock = TrainClock(elapsed)
        timers = (Every(cfg.sample_minutes * 60), Every(cfg.eval_minutes * 60), Every(cfg.ckpt_minutes * 60))
        t_log, n_log, bad = time.time(), 0, 0
        clock.start()
        while True:
            progress = clock.now() / budget
            if (cfg.max_steps and step >= cfg.max_steps) or (not cfg.max_steps and progress >= 1):
                break
            lr = cosine_interp(*cfg.lr, progress)
            beta2 = cosine_interp(*cfg.beta2, progress)
            for o in [opt_G, *opts.values()]:
                set_optimizer_hparams(o, lr=lr, beta2=beta2)
            if cfg.wm_lr_mult != 1.0:
                opt_G.param_groups[1]["lr"] = lr * cfg.wm_lr_mult
            slots[0].gamma = log_cosine_interp(*cfg.gamma_lat, progress)
            slots[1].gamma = log_cosine_interp(*cfg.gamma_img, progress)
            slots[2].gamma = log_cosine_interp(*cfg.gamma_T, progress)
            c_lat.p = c_img.p = cosine_interp(*cfg.aug_p, progress)
            mse_w = log_cosine_interp(*cfg.mse_weight, progress)
            ot_w = log_cosine_interp(*cfg.ot_weight, progress)
            # critics
            real, fake, cond, _ = make_batch(G_img, G_wm, with_grad=False)
            d_stats = trainer.d_step(real, {k: v.detach() for k, v in fake.items()}, cond, step)
            # generators
            real, fake, cond, extra = make_batch(G_img, G_wm, with_grad=True)
            adv, g_stats = trainer.g_adversarial_loss(real, fake, cond)
            mse = (extra["preds"] - extra["target"]).square().mean()
            mse_ctx = context_mse(extra)
            ot = (extra["zi"] - extra["noise"]).square().mean()
            if cfg.wm_score == "mse":
                anchor, anchor_ctx = mse, mse_ctx
            else:
                anchor = score_anchor(cfg.wm_score, extra["samples"], extra["target"])
                anchor_ctx = score_anchor(cfg.wm_score, extra["ctx_samples"], extra["ctx_target"])
            if cfg.wm_adv_cap > 0:  # reference: the anchor's gradient as weighted in the loss below
                cap_adversarial_scale(adv, extra["preds_adv"], mse_w * anchor, extra["preds"], cfg.wm_adv_cap,
                                      adv_scale)
            loss = adv + mse_w * (anchor + anchor_ctx) + ot_w * ot
            opt_G.zero_grad(set_to_none=True)
            if opt_dec is not None:
                opt_dec.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(G_img.parameters()) + list(G_wm.parameters()), 10.0)
            opt_G.step()
            dec_stats = decoder_step(dec_adv_at(cfg.dec_adv, progress)) if opt_dec is not None else {}
            nimg += cfg.batch
            step += 1
            beta = ema_beta(cfg.batch, cosine_interp(*cfg.ema_kimg, progress), nimg)
            E_img.update(G_img, beta)
            E_wm.update(G_wm, beta)
            n_log += 1
            if step % cfg.log_every == 0:
                dt = time.time() - t_log
                stats = {**to_floats(d_stats), **to_floats(g_stats), **to_floats(dec_stats),
                         "wm_mse": float(mse.detach()), "wm_mse_ctx": float(mse_ctx.detach()), "mse_w": mse_w,
                         "ot": float(ot), "ot_w": ot_w, "lr": lr, "wm_adv_scale": adv_scale["s"],
                         "it_per_s": n_log / max(dt, 1e-9)}
                if cfg.wm_score != "mse":
                    stats["wm_score"] = float((anchor + anchor_ctx).detach())
                if cfg.wm_lr_mult != 1.0:
                    stats["wm_lr"] = opt_G.param_groups[1]["lr"]
                bad = bad + 1 if not all(math.isfinite(v) for v in stats.values()) else 0
                if bad >= 3:
                    raise FloatingPointError("world-GAN diverged (non-finite losses); resume from last checkpoint")
                rd.log_metrics(kind="train", step=step, kimg=nimg / 1000, hours=clock.now() / 3600, **stats)
                rd.write_status(stage="worldgan", step=step, hours=clock.now() / 3600, budget_hours=cfg.gan_hours,
                                **stats)
                if step % (cfg.log_every * 10) == 0 or cfg.max_steps:
                    rd.print(f"wgan step {step} " + " ".join(f"{k}={v:.4g}" for k, v in stats.items()))
                t_log, n_log = time.time(), 0
            if timers[0]() or (cfg.max_steps and step == cfg.max_steps):
                clock.pause()
                with torch.no_grad(), autocast(device, cfg.amp):
                    c = F.normalize(emb_t[:16 % len(emb_t) or 16][:16], dim=-1)
                    c = c[torch.arange(16, device=device) % len(c)]
                    zi = E_img.model(torch.randn(16, lc, ls, ls, device=device),
                                     torch.randn(16, cfg.G_img.z_global_dim, device=device), c)
                save_grid(decode_nograd(zi), rd.path / "samples" / f"images_step{step:06d}.png", nrow=4,
                          max_side=2048)
                clock.start()
            if timers[1]():
                clock.pause()
                evaluate(f"step{step:06d}")
                clock.start()
            if timers[2]():
                clock.pause()
                checkpoint()
                clock.start()
        clock.pause()
        checkpoint()
        final = evaluate("final")
        torch.save({"E_img": E_img.state_dict(), "E_wm": E_wm.state_dict(),
                    "G_img_config": dataclasses.asdict(cfg.G_img), "wm_config": dataclasses.asdict(cfg.wm),
                    "metrics": final, "vae_path": str(vae_path), **decoder_state()}, out_path)
        rd.mark_done({"final": final, "budget_hours": cfg.gan_hours, "steps": step, "decoder_fine_tuned": tuned})
        del bank, test, trainer
        gc.collect()
        torch.cuda.empty_cache()
        return out_path


# --------------------------------------------------------------------------------------
# generation API (the "one system with a world-model toggle")
# --------------------------------------------------------------------------------------

def load_tuned_decoder(vae, world_state: dict) -> bool:
    """Put the decoder that world_gan.pt's generators trained with into ``vae``, if the stage fine-tuned one (key
    "decoder"); False (``vae`` unchanged) when it kept vae.pt's."""
    if "decoder" not in world_state:
        return False
    vae.decoder.load_state_dict(world_state["decoder"])
    return True


class WorldGANSystem:
    """Loads VAE + G_img + world model + SR and generates images or videos (decoding with the fine-tuned decoder
    when the world-GAN stage trained one)."""

    def __init__(self, world_path: Path, sr_path: Path, device, amp: bool = True):
        st = torch.load(world_path, map_location="cpu", weights_only=False)
        self.vae = load_vae(st["vae_path"], device).requires_grad_(False).eval()
        self.decoder_fine_tuned = load_tuned_decoder(self.vae, st)
        self.G_img = LatentGenerator(LatentGeneratorConfig(**st["G_img_config"])).to(device).eval()
        self.G_img.load_state_dict(st["E_img"])
        self.G_wm = WorldModel(WorldModelConfig(**st["wm_config"])).to(device).eval()
        self.G_wm.load_state_dict(st["E_wm"])
        ss = torch.load(sr_path, map_location="cpu", weights_only=False)
        self.sr = SRNet(SRConfig(**ss["sr_config"])).to(device).eval()
        self.sr.load_state_dict(ss["net"])
        self.device, self.amp = device, amp
        self.lc, self.ls = self.G_img.cfg.latent_channels, self.G_img.cfg.latent_size

    @torch.no_grad()
    def first_latents(self, c: torch.Tensor) -> torch.Tensor:
        b = c.shape[0]
        with autocast(self.device, self.amp):
            return self.G_img(torch.randn(b, self.lc, self.ls, self.ls, device=self.device),
                              torch.randn(b, self.G_img.cfg.z_global_dim, device=self.device), c).float()

    @torch.no_grad()
    def render(self, z: torch.Tensor, hires: bool = True) -> torch.Tensor:
        with autocast(self.device, self.amp):
            x = self.vae.decode_normalized(z).float().clamp(-1, 1)
            return self.sr(x).float().clamp(-1, 1) if hires else x

    @torch.no_grad()
    def generate(self, c: torch.Tensor, frames: int = 1, world_model: bool = True, hires: bool = True,
                 first_latent: torch.Tensor | None = None) -> torch.Tensor:
        """frames=1 or world_model=False -> images (B,3,H,W); otherwise videos (B,T,3,H,W)."""
        z0 = self.first_latents(c) if first_latent is None else first_latent
        if frames <= 1 or not world_model:
            return self.render(z0, hires)
        with autocast(self.device, self.amp):
            seq = torch.cat([z0[:, None], slide_rollout(self.G_wm, z0[:, None], frames - 1, c)], dim=1)
        out = [self.render(seq[:, t], hires) for t in range(frames)]
        return torch.stack(out, dim=1)


def write_video(frames: torch.Tensor, path: Path, fps: int = 15) -> None:
    """(T,3,H,W) in [-1,1] -> mp4 (cv2) ; also a small GIF preview next to it."""
    import cv2
    from PIL import Image

    arr = ((frames.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    h, w = arr.shape[1:3]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in arr:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    small = [Image.fromarray(f).resize((256, 256), Image.BILINEAR) for f in arr]
    small[0].save(path.with_suffix(".gif"), save_all=True, append_images=small[1:], duration=int(1000 / fps), loop=0)


@torch.no_grad()
def final_eval(cfg: Task5Config, low, seg, hr, hr_clip, emb, gap, world_path: Path, sr_path: Path, device,
               run_dir: Path) -> dict:
    rd = RunDir(run_dir, config=cfg)
    with rd.capture_errors():
        sys_ = WorldGANSystem(world_path, sr_path, device, cfg.amp)
        feat = make_feature_fn(cfg.metrics, device)
        judge, clip_feat = eval_judge(cfg.clip_eval, cfg.smoke, device)
        emb_t = F.normalize(torch.from_numpy(emb).to(device), dim=-1)
        n_clips = len(emb)
        hold = torch.arange(n_clips - cfg.holdout_clips, n_clips, device=device)
        crop = 299 if cfg.hr_res >= 299 else cfg.hr_res // 2

        def rand_crop(x):
            y = int(torch.randint(0, x.shape[-2] - crop + 1, ()))
            xx = int(torch.randint(0, x.shape[-1] - crop + 1, ()))
            return x[..., y:y + crop, xx:xx + crop]

        valid_hr = np.where(hr_clip >= 0)[0]
        rf_full, rf_patch, rf_clip = [], [], []
        for i in range(0, min(len(valid_hr), 5000), 32):
            x = torch.from_numpy(np.ascontiguousarray(hr[valid_hr[i:i + 32]])).to(device).permute(0, 3, 1, 2)
            x = x.float() / 127.5 - 1
            rf_full.append(feat(x).cpu().numpy())
            rf_patch.append(feat(rand_crop(x)).cpu().numpy())
            rf_clip.append(clip_feat(x).cpu().numpy())
        rf_full, rf_patch = np.concatenate(rf_full), np.concatenate(rf_patch)
        # ---- image mode (world model OFF) ----
        ff, fp, fc = [], [], []
        for i in range(0, cfg.eval_images, 16):
            b = min(16, cfg.eval_images - i)
            c = emb_t[torch.randint(n_clips, (b,), device=device)]
            x = sys_.generate(c, frames=1)
            ff.append(feat(x).cpu().numpy())
            fp.append(feat(rand_crop(x)).cpu().numpy())
            fc.append(clip_feat(x).cpu().numpy())
        ff, fp = np.concatenate(ff), np.concatenate(fp)
        m = {}
        sub = min(1000, len(rf_full), len(ff))
        mu, s = gaussian_stats(rf_full)
        m["image_fid_1024"] = frechet_distance(mu, s, *gaussian_stats(ff))
        m["image_fd_clip_1024"] = frechet_distance(*gaussian_stats(np.concatenate(rf_clip)),
                                                   *gaussian_stats(np.concatenate(fc)))
        m["image_kid_1024_x1000"] = kid(rf_full, ff, subset_size=sub)[0] * 1000
        m["image_patch_kid_x1000"] = kid(rf_patch, fp, subset_size=min(1000, len(rf_patch), len(fp)))[0] * 1000
        p, r = precision_recall(rf_full[:sub * 3], ff[:sub * 3])
        m["image_precision"], m["image_recall"] = p, r
        # ---- video mode (world model ON): frame quality over time + temporal smoothness ----
        vids_dir = rd.path / "videos"
        vids_dir.mkdir(parents=True, exist_ok=True)
        late_feats, step_lpips_gen = [], []
        n_v = cfg.eval_videos
        for i in range(0, n_v, 4):
            b = min(4, n_v - i)
            c = emb_t[hold[torch.randint(len(hold), (b,), device=device)]]
            v = sys_.generate(c, frames=cfg.video_frames)            # (b,T,3,H,W) at hr
            late = v[:, cfg.video_frames // 2:].flatten(0, 1)
            late_feats.append(feat(late).cpu().numpy())
            step_lpips_gen.append((v[:, 1:] - v[:, :-1]).abs().mean().item())
            if i == 0:
                for j in range(b):
                    write_video(v[j], vids_dir / f"holdout_cond_{j}.mp4", cfg.fps)
        late_feats = np.concatenate(late_feats)
        m["video_late_frame_kid_1024_x1000"] = kid(rf_full, late_feats, subset_size=min(1000, len(late_feats)))[0] * 1000
        m["video_mean_abs_frame_diff_1024"] = float(np.mean(step_lpips_gen))
        # temporal change per 15 fps step at 256 px: generated (decoder output) vs real held-out clips
        gen_d = []
        for i in range(0, min(n_v, 16), 4):
            c = emb_t[hold[torch.randint(len(hold), (4,), device=device)]]
            v = sys_.generate(c, frames=cfg.video_frames, hires=False)
            gen_d.append((v[:, 1:] - v[:, :-1]).abs().mean().item())
        hold_frames = np.where(seg >= n_clips - cfg.holdout_clips)[0]
        real_d = []
        for k in hold_frames[:-1:7][:200]:
            if seg[k] == seg[k + 1]:
                xa = torch.from_numpy(np.asarray(low[k])).float() / 127.5 - 1
                xb = torch.from_numpy(np.asarray(low[k + 1])).float() / 127.5 - 1
                real_d.append((xa - xb).abs().mean().item())
        m["video_mean_abs_frame_diff_256"] = float(np.mean(gen_d))
        m["real_mean_abs_frame_diff_256"] = float(np.mean(real_d)) if real_d else float("nan")
        # ---- prompts: images + videos ----
        prompts = SCENE_PROMPTS
        if judge is not None:
            from cocogoat.tasks.task4_hires import text_conditions

            c_txt = text_conditions(prompts, gap, cfg.clip_cond, device)
            t_eval = judge.encode_text(prompts)
        else:
            c_txt, t_eval = F.normalize(torch.randn(len(prompts), 768, device=device), dim=-1), None
        grid, match, other = [], [], []
        for j in range(len(prompts)):
            imgs = sys_.generate(c_txt[j:j + 1].expand(4, -1), frames=1)
            grid.append(F.interpolate(imgs, size=(256, 256), mode="bicubic", antialias=True))
            if judge is not None:
                e = judge.encode_images(imgs)
                sims = e @ t_eval.T
                match.append(float(sims[:, j].mean()))
                other.append(float(torch.cat([sims[:, :j], sims[:, j + 1:]], 1).mean()))
            vid = sys_.generate(c_txt[j:j + 1], frames=cfg.video_frames)[0]
            write_video(vid, vids_dir / f"prompt{j}.mp4", cfg.fps)
            save_grid(F.interpolate(vid[::max(1, cfg.video_frames // 8)], size=(256, 256), mode="bicubic",
                                    antialias=True), rd.path / "samples" / f"prompt{j}_strip.png", nrow=8)
        save_grid(torch.cat(grid), rd.path / "samples" / "prompts_images.png", nrow=4)
        if match:
            m["clip_score_matched"], m["clip_score_mismatched"] = float(np.mean(match)), float(np.mean(other))
        rd.write_json("final_metrics.json", m)
        (rd.path / "report.md").write_text(summarize_metrics_md(
            "Task 5 - latent world-GAN at 1024 px (image + video modes)", m,
            ["image_*: world model OFF (G_img -> decoder -> SR), vs real Inter4K frames at 1024 (Inception at 299, "
             "antialiased); image_patch_kid: native-resolution 299 px crops; image_fd_clip_1024: Frechet distance "
             "of the same images in CLIP B/32 space (L2-normalised embeddings), a check on FID that does not rest on "
             "ImageNet classes (Kynkaanniemi et al., ICLR 2023). Compare it between runs only: its scale is not FID's.",
             "video_*: world model ON; late-frame KID uses the second half of each generated clip (drift check); "
             "mean abs frame diff (256 px): generated vs real temporal change per 15 fps step (too low = frozen "
             "video, too high = flicker).",
             "Videos: videos/*.mp4 (+ .gif previews); prompt strips: samples/prompt*_strip.png; "
             "prompt images: samples/prompts_images.png.", "Prompts: " + "; ".join(prompts)]
            + (["Decoder: these outputs were decoded with the fine-tuned decoder of the world-GAN stage (world_gan.pt, "
                "key 'decoder'; the SR stage's VAE round trip uses it too if world_gan.pt existed when the SR stage "
                "ran). Its reconstructions of held-out frames: the world-GAN stage's eval rows (rec_fid, rec_psnr; "
                "vae.pt's decoder: rec_fid_start, rec_psnr_start)."]
               if sys_.decoder_fine_tuned else [])))
        rd.mark_done(m)
        rd.print("final: " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
        return m


def run(cfg: Task5Config) -> dict:
    check_decoder_options(cfg)
    device = setup_torch(cfg.device)
    seed_everything(cfg.seed)
    root = Path(cfg.run_dir)
    assert all(ch.isalnum() or ch in "-_" for ch in cfg.sr_tag), f"sr_tag must be a plain name: {cfg.sr_tag!r}"
    tag = f"_{cfg.sr_tag}" if cfg.sr_tag else ""
    for sub in ("", "vae", "worldgan", f"sr{tag}", f"eval{tag}"):
        (root / sub).mkdir(parents=True, exist_ok=True)
        rotate_old_error(root / sub)
    rd = RunDir(root, config=cfg)
    with rd.capture_errors():
        rd.print(f"env: {describe_env()}")
        if cfg.smoke and not cfg.local_clips:
            cfg.local_clips = str(make_fake_clips(LOCAL_CACHE / "fake_inter4k", 3, 60, (160, 128))[0].parent)
        low, seg, hr, hr_clip, emb, gap = prepare_data(cfg, rd, device)
        if cfg.stage == "data":
            return {}
        vae_path = root / "vae" / "vae.pt"
        world_path = root / "worldgan" / "world_gan.pt"
        sr_path = root / f"sr{tag}" / "sr.pt"
        n_clips = int(seg.max()) + 1
        if not cfg.smoke and cfg.holdout_clips > n_clips // 10:  # small --max_clips subsets: keep 90% for training
            cfg.holdout_clips = max(1, n_clips // 10)
            rd.print(f"holdout reduced to {cfg.holdout_clips} clips for a {n_clips}-clip subset")
        train_mask = seg < n_clips - cfg.holdout_clips
        if cfg.stage in ("vae", "all"):
            vcfg = cfg.vae_stage
            vcfg.resolution, vcfg.metrics, vcfg.amp, vcfg.force = cfg.low_res, cfg.metrics, cfg.amp, cfg.force
            tr = ClipBank(np.asarray(low[train_mask]), seg[train_mask], device)
            te = ClipBank(np.asarray(low[~train_mask][:2000]), seg[~train_mask][:2000], device)
            vae_path = train_vae(vcfg, tr, te, device, root / "vae")
            del tr, te
            torch.cuda.empty_cache()
        if cfg.stage in ("worldgan", "all"):
            world_path = train_worldgan(cfg, vae_path, low, seg, emb, device, root / "worldgan")
        if cfg.stage in ("sr", "all"):
            t4 = Task4Config(run_dir=str(root), low_res=cfg.low_res, hr_res=cfg.hr_res, sr=cfg.sr,
                             sr_hours=cfg.sr_hours, metrics=cfg.metrics, amp=cfg.amp, force=cfg.force,
                             max_steps=cfg.max_steps, log_every=cfg.log_every, eval_minutes=cfg.eval_minutes,
                             ckpt_minutes=cfg.ckpt_minutes)
            if cfg.smoke:
                t4.sr_D = DiscriminatorConfig(resolution=32, channels={32: 16, 16: 16, 8: 16, 4: 16}, blocks=1,
                                              expansion=2.0, attn_res=(8,), heads=2)
                t4.sr_crop, t4.sr_batch = 32, 2
            t4.sr_mapped_prob = cfg.sr_mapped_prob
            vae = load_vae(str(vae_path), device).requires_grad_(False).eval()
            if world_path.exists():  # the round trip through the decoder that generation uses
                if load_tuned_decoder(vae, torch.load(world_path, map_location="cpu", weights_only=False)):
                    rd.print("SR: the VAE round trip decodes with the world GAN's fine-tuned decoder")
            elif cfg.dec_ft:
                rd.print("warning: no world_gan.pt yet, so the SR's VAE round trip (sr_mapped_prob, the *_mapped "
                         "validation) decodes with vae.pt's decoder, not the fine-tuned one that generation will use")
            scale = cfg.hr_res // cfg.low_res

            @torch.no_grad()
            def lr_map(x):  # 1024 px frames -> what the SR meets at generation: the decoder's rendering at 256 px
                with autocast(device, cfg.amp):
                    return vae.decode_normalized(vae.encode_normalized(F.avg_pool2d(x, scale))).float()

            hr_train = np.where((hr_clip >= 0) & (hr_clip < n_clips - cfg.holdout_clips))[0]
            # a lazy view, not hr[hr_train]: the SR bank is filled chunk by chunk from the memory map, without a
            # full host copy of the training frames (8,550 x 1024 px = 25 GiB for the full dataset)
            sr_path = train_sr(t4, _Rows(hr, hr_train) if len(hr_train) < len(hr_clip) else hr, device,
                               root / f"sr{tag}", lr_map=lr_map)
            del vae
            torch.cuda.empty_cache()
        if cfg.stage in ("eval", "all"):
            return final_eval(cfg, low, seg, hr, hr_clip, emb, gap, world_path, sr_path, device, root / f"eval{tag}")
        return {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--run_dir", default=None)
    ap.add_argument("--gan_hours", type=float, default=None)
    ap.add_argument("--sr_hours", type=float, default=None)
    ap.add_argument("--vae_hours", type=float, default=None)
    ap.add_argument("--max_clips", type=int, default=None)
    ap.add_argument("--local_clips", default=None)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval_horizon", type=int, default=None, help="frames generated in periodic evaluations")
    ap.add_argument("--video_frames", type=int, default=None, help="length of generated videos (final eval)")
    ap.add_argument("--override", default=None)
    args = ap.parse_args(argv)
    cfg = Task5Config()
    if args.smoke:
        cfg = smoke_config(cfg)
    for k in ["stage", "run_dir", "gan_hours", "sr_hours", "max_clips", "local_clips", "max_steps", "device",
              "eval_horizon", "video_frames"]:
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
