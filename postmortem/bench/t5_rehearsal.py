"""Dress rehearsal of Task 5's VAE and world-GAN stages at a CPU scale. Task 5 has never trained: on Colab it ran out
of memory at the first batch of the world-GAN stage.

Real code, unchanged: task5_world_gan.run() with stage "vae" (task2_world.train_vae with Task 5's VAE settings:
resize decoder, half-side crops, critic from 35% of the budget) and then stage "worldgan" (train_worldgan: three
critics, key/value-cached rollout, context MSE, every time-based schedule over the whole budget, periodic
evaluation with the copy-last-frame baseline). Reduced: 64 px frames (8x8x16 latents), small models, batch 16,
fp32 (CPU autocast is off anyway), no gradient checkpointing (it only saves memory).
Data: coloured Moving MNIST (2 bouncing digits) at 64 px; training clips use MNIST-train digits, held-out clips
MNIST-test digits (new shapes, same dynamics). Conditioning, standing in for Task 5's CLIP image embedding of
each clip's middle frame: ResNet-18 features of the middle frame, centred, randomly projected to 768-d and
normalised. Image FD uses ResNet-18 features (the benches' metric; no Inception weights offline).
Usage (repo root): PYTHONPATH=. python postmortem/bench/t5_rehearsal.py --mnist DIR --out DIR [--threads 3]
A second arm can reuse a finished VAE: copy its vae/ folder into the new --out and pass --stages worldgan.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gan_bench import features  # noqa: E402

import cocogoat.tasks.task2_world as t2  # noqa: E402
import cocogoat.tasks.task5_world_gan as t5  # noqa: E402
from cocogoat.data.video import colored_moving_mnist, load_mnist_digits  # noqa: E402
from cocogoat.models.gan2d import DiscriminatorConfig  # noqa: E402
from cocogoat.models.latent_gan import LatentGeneratorConfig  # noqa: E402
from cocogoat.models.vae import VAEConfig  # noqa: E402
from cocogoat.models.world import WorldModelConfig  # noqa: E402
from cocogoat.tasks.common import apply_overrides, parse_override  # noqa: E402


def make_data(mnist: str, n_train: int, n_hold: int, frames: int, ref_train: int = 0):
    clips = np.concatenate([colored_moving_mnist(load_mnist_digits(mnist, True), n_train, frames, 64, 2, seed=0),
                            colored_moving_mnist(load_mnist_digits(mnist, False), n_hold, frames, 64, 2, seed=1)])
    n = len(clips)
    mid = torch.from_numpy(clips[:, frames // 2]).permute(0, 3, 1, 2).float() / 127.5 - 1
    f = features(mid)
    # ref_train > 0 centres on the first ref_train training clips and the held-out ones (0: on all clips), so a
    # run with more training clips keeps the conditioning vectors of a run with ref_train (postmortem E6 D4)
    f -= (f[np.r_[0:ref_train, n_train:n]] if ref_train else f).mean(0)
    emb = f @ (np.random.default_rng(0).normal(size=(f.shape[1], 768)) / np.sqrt(f.shape[1]))
    emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)
    low, seg = clips.reshape(-1, 64, 64, 3), np.repeat(np.arange(n), frames)
    hr, hr_clip = np.zeros((1, 128, 128, 3), np.uint8), np.full(1, -1)  # SR and final evaluation are not run
    return low, seg, hr, hr_clip, emb, {"mu_img": emb.mean(0), "mu_txt": np.zeros(768, np.float32)}


def rehearsal_config(args) -> t5.Task5Config:
    cfg = t5.Task5Config(run_dir=args.out, low_res=64, frames_per_clip=args.frames, holdout_clips=args.hold,
                         gan_hours=args.gan_hours, batch=args.batch, amp=False, grad_checkpoint=False,
                         eval_images=1000, log_every=25, sample_minutes=15.0, eval_minutes=15.0, ckpt_minutes=15.0)
    v = cfg.vae_stage  # Task 5's VAE settings, smaller: same decoder type, crop ratio, critic start and gamma
    v.vae = VAEConfig(channels=(32, 64, 128, 128), blocks=(1, 1, 1, 1), mid_blocks=1, up="resize")
    v.vae_hours, v.vae_crop, v.vae_batch = args.vae_hours, 32, 16
    v.vae_D = DiscriminatorConfig(channels={64: 32, 32: 64, 16: 96, 8: 96, 4: 96}, blocks=1, expansion=2.0,
                                  attn_res=(8,))
    cfg.G_img = LatentGeneratorConfig(latent_channels=16, latent_size=8, z_global_dim=32, w_dim=128, cond_dim=64,
                                      cond_vector_dim=768, width=128, depth=4, heads=4, expansion=2.0, attn_every=2)
    cfg.wm = WorldModelConfig(latent_channels=16, latent_size=8, patch=1, dim=128, depth=4, heads=4, max_frames=8,
                              cond_dim=768, noise_dim=8)
    small = dict(blocks=1, expansion=2.0, cond_vector_dim=768)
    cfg.D_lat = DiscriminatorConfig(resolution=8, in_channels=16, channels={8: 128, 4: 128}, attn_res=(8,), **small)
    cfg.D_img = DiscriminatorConfig(resolution=64, channels={64: 32, 32: 64, 16: 128, 8: 128, 4: 128},
                                    attn_res=(8,), **small)
    cfg.D_T = DiscriminatorConfig(resolution=8, in_channels=64, channels={8: 128, 4: 128}, attn_res=(8,), **small)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist", required=True, help="folder holding torchvision's MNIST/ (downloaded if missing)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default="vae,worldgan")
    ap.add_argument("--train_clips", type=int, default=360)
    ap.add_argument("--hold", type=int, default=40)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--vae_hours", type=float, default=0.5)
    ap.add_argument("--gan_hours", type=float, default=2.5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--override", default=None, help="JSON applied to the Task5Config, e.g. '{\"wm_adv_cap\": 1.0}'")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    data = make_data(args.mnist, args.train_clips, args.hold, args.frames)
    t5.prepare_data = lambda cfg, rd, device: data

    def feat_fn(kind, device):
        return lambda x: torch.from_numpy(features(x.detach().float().cpu())).float()

    t5.make_feature_fn = t2.make_feature_fn = feat_fn
    for stage in args.stages.split(","):
        cfg = rehearsal_config(args)
        apply_overrides(cfg, parse_override(args.override))
        cfg.stage = stage
        t5.run(cfg)


if __name__ == "__main__":
    main()
