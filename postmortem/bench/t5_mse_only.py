"""Control for the Task 5 rehearsal (bench/t5_rehearsal.py): its world model trained on the MSE terms alone.

Same world model, latents (the rehearsal's VAE), batches, conditioning, context noise, optimiser (Adam with
beta1 = 0, the stage's lr and beta2 schedules at the rehearsal's pace) and gradient clipping as the world-GAN
stage, with no critic: loss = rollout MSE + context MSE. Every 100 steps it prints the held-out latent MSE per
rollout step (the first ctx + roll frames of each held-out clip) next to copying the last context frame. Used for
Task 5 root cause 10 (postmortem.md): can this world model leave "copy the last frame" without the critics?

Usage (repo root): PYTHONPATH=. python postmortem/bench/t5_mse_only.py --run DIR --mnist DIR --out FILE.json"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_rehearsal as R  # noqa: E402
import cocogoat.tasks.task5_world_gan as t5  # noqa: E402
from cocogoat.data.video import ClipBank, LatentClipBank  # noqa: E402
from cocogoat.models.vae import load_vae  # noqa: E402
from cocogoat.models.world import WorldModel  # noqa: E402
from cocogoat.tasks.task4_hires import perturb  # noqa: E402
from cocogoat.train.adversarial import make_adam  # noqa: E402
from cocogoat.train.utils import cosine_interp, set_optimizer_hparams  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the rehearsal's --out (reads vae/vae.pt)")
    ap.add_argument("--mnist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--pace", type=float, default=0.47 / (2.5 * 698),
                    help="schedule progress per step (the rehearsal's control arm: 698 steps in 0.47 of 2.5 h)")
    ap.add_argument("--train_clips", type=int, default=360)
    ap.add_argument("--hold", type=int, default=40)
    ap.add_argument("--frames", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    args = argparse.Namespace(out=a.run, frames=a.frames, hold=a.hold, gan_hours=2.5, batch=16, vae_hours=0.5)
    cfg = R.rehearsal_config(args)
    low, seg, _, _, emb, _ = R.make_data(a.mnist, a.train_clips, a.hold, a.frames)
    dev = torch.device("cpu")
    vae = load_vae(Path(a.run) / "vae" / "vae.pt", dev).requires_grad_(False).eval()
    lc, ls = vae.cfg.latent_channels, cfg.low_res // vae.cfg.downsample
    train = seg < a.train_clips
    bank = LatentClipBank(t5._Rows(low, np.flatnonzero(train)), seg[train], vae.encode_normalized, dev)
    T = cfg.ctx + cfg.roll
    cfg.wm.latent_channels, cfg.wm.latent_size, cfg.wm.max_frames = lc, ls, T - 1
    G_wm = WorldModel(cfg.wm)
    emb_t = torch.from_numpy(emb)
    held = range(a.train_clips, a.train_clips + a.hold)
    hold_idx = np.concatenate([np.flatnonzero(seg == s)[:T] for s in held])
    with torch.no_grad():
        x = ClipBank.to_float(torch.from_numpy(low[hold_idx]).permute(0, 3, 1, 2))
        zh = vae.encode_normalized(x).float().view(a.hold, T, lc, ls, ls)
    ch = F.normalize(emb_t[torch.tensor(list(held))], dim=-1)
    copy = [(zh[:, cfg.ctx - 1] - zh[:, cfg.ctx + k]).square().mean().item() for k in range(cfg.roll)]
    copy_ctx = (zh[:, :cfg.ctx - 1] - zh[:, 1:cfg.ctx]).square().mean().item()
    opt = make_adam(G_wm.parameters(), cfg.lr[0], cfg.beta2[0])
    rows, t0 = [], time.time()
    for step in range(a.steps + 1):
        if step % 100 == 0:
            G_wm.eval()
            with torch.no_grad():
                preds, ctxp = G_wm.rollout_cached(zh[:, :cfg.ctx], cfg.roll, ch, return_context=True)
            G_wm.train()
            r = {"step": step,
                 "hold_wm": [(preds[:, k].float() - zh[:, cfg.ctx + k]).square().mean().item()
                             for k in range(cfg.roll)],
                 "hold_copy": copy, "hold_ctx": (ctxp.float() - zh[:, 1:cfg.ctx]).square().mean().item(),
                 "hold_copy_ctx": copy_ctx, "sec": time.time() - t0}
            rows.append(r)
            print(json.dumps(r), flush=True)
            Path(a.out).write_text(json.dumps(rows))
        if step == a.steps:
            break
        progress = step * a.pace
        set_optimizer_hparams(opt, lr=cosine_interp(*cfg.lr, progress), beta2=cosine_interp(*cfg.beta2, progress))
        z, segs = bank.sample_clips(cfg.batch, T)
        c = perturb(emb_t[segs], cfg.cond_noise)
        ctx_z = z[:, :cfg.ctx] + cfg.ctx_noise * torch.randn_like(z[:, :cfg.ctx])
        preds, ctx_preds = G_wm.rollout_cached(ctx_z, cfg.roll, c, return_context=True)
        mse = (preds.float() - z[:, cfg.ctx:]).square().mean()
        mse_ctx = (ctx_preds.float() - z[:, 1:cfg.ctx]).square().mean()
        opt.zero_grad(set_to_none=True)
        (mse + mse_ctx).backward()
        torch.nn.utils.clip_grad_norm_(G_wm.parameters(), 10.0)
        opt.step()


if __name__ == "__main__":
    main()
