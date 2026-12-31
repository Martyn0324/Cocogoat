"""CPU proxy for the Task 2 world model: memorisation, and the evaluation context length.

Data: grayscale Moving MNIST at 32 px (MNIST digits area-downsampled to 14 px, 2 digits, bouncing), turned into
16x8x8 "latents" by pixel_unshuffle(4) (lossless, so no VAE error enters) and normalised to mean 0 / std 1.
Training sequences use MNIST-train digits, held-out sequences use MNIST-test digits (new shapes, same dynamics).
The default data size (256 sequences x 20 frames = 5,120 frames) matches the Shelter training set (5,130 frames
in ~244 shots of ~21 frames).

Model and training step are the project's own: cocogoat.models.world.WorldModel and the step of
cocogoat.tasks.task2_world.train_world_model (16-frame clips, pixel x-flip, context noise U(0, 0.1), teacher-forced
MSE + 3-step self-rollout loss on 25% of the batch with weight 0.5, AdamW betas (0.9, 0.95) wd 0.01, 300 warm-up
steps, cosine LR 3e-4 -> 3e-5, grad clip 1). fp32 (no autocast on CPU).

Deviation from Task 2, for CPU speed: patch 2 (16 tokens per frame of 2x2 latent cells) instead of patch 1 (64
tokens); 1 token per cell is 4x slower here. Neither hypothesis tested depends on the token size.

max_frames is 65 as in the Colab run (max(clip_len, eval_context + 1) with eval_context 64). Each evaluation logs:
  test_tf[c]   held-out next-frame MSE from a context of c frames, absolute positions 0..c-1 (Colab protocol: the
               Colab evaluation gave 42 context frames, so its t+1 prediction came from position 41)
  test_win[c]  the same prediction with the attention window cut to clip_len frames (positions 0..15 only; older
               frames reach the model through the EMA memory, as in WorldModel.rollout)
  copy[c]      repeat the last context frame
  train_tf[c]  next-frame MSE on training sequences (memorisation probe), c <= 19
  ro_*         mean MSE of 8-step rollouts from 15 / 42 context frames (absolute and windowed)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cocogoat.data.video import load_mnist_digits  # noqa: E402
from cocogoat.models.world import WorldModel, WorldModelConfig, ema_memory  # noqa: E402
from cocogoat.nn import count_params  # noqa: E402
from cocogoat.train.utils import cosine_interp, set_optimizer_hparams  # noqa: E402

TF_CTX = (1, 2, 4, 8, 15, 16, 17, 20, 24, 32, 42, 64)
WIN_CTX = (16, 24, 42, 64)


def moving_mnist(digits: np.ndarray, n_seq: int, frames: int, size: int = 32, digit: int = 14, n_digits: int = 2,
                 speed=(1.0, 2.0), seed: int = 0) -> np.ndarray:
    """(n_seq, frames, size, size) float32 in [0, 1]; digits bounce off the borders at constant speed."""
    rng = np.random.default_rng(seed)
    d = F.interpolate(torch.from_numpy(digits).float()[:, None] / 255, size=(digit, digit), mode="area")[:, 0].numpy()
    out = np.zeros((n_seq, frames, size, size), np.float32)
    lim = size - digit
    for s in range(n_seq):
        for _ in range(n_digits):
            img = d[rng.integers(len(d))]
            pos = rng.uniform(0, lim, 2)
            theta = rng.uniform(0, 2 * np.pi)
            vel = np.array([np.sin(theta), np.cos(theta)]) * rng.uniform(*speed)
            for t in range(frames):
                y, x = int(round(pos[0])), int(round(pos[1]))
                region = out[s, t, y:y + digit, x:x + digit]
                np.maximum(region, img, out=region)
                pos = pos + vel
                for k in range(2):
                    if pos[k] < 0:
                        pos[k], vel[k] = -pos[k], -vel[k]
                    elif pos[k] > lim:
                        pos[k], vel[k] = 2 * lim - pos[k], -vel[k]
    return out


def to_latents(frames: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """(B, T, 32, 32) -> (B, T, 16, 8, 8) normalised."""
    b, t, h, w = frames.shape
    z = F.pixel_unshuffle(frames.reshape(b * t, 1, h, w), 4)
    return ((z - mean) / std).view(b, t, *z.shape[1:])


def sample_clips(frames: torch.Tensor, batch: int, length: int, flip: bool, gen: torch.Generator) -> torch.Tensor:
    n, t = frames.shape[:2]
    seq = torch.randint(n, (batch,), generator=gen)
    st = torch.randint(t - length + 1, (batch,), generator=gen)
    clips = frames[seq[:, None], st[:, None] + torch.arange(length)[None]]
    if flip:
        f = torch.rand(batch, generator=gen) < 0.5
        clips = torch.where(f[:, None, None, None], clips.flip(-1), clips)
    return clips


@torch.no_grad()
def windowed_next(wm: WorldModel, z: torch.Tensor, c: int, window: int) -> torch.Tensor:
    """Prediction of frame c from frames 0..c-1, attending to the last ``window`` frames (EMA over all of them)."""
    mem = ema_memory(z[:, :c], wm.cfg.ema_decays)
    lo = max(0, c - window)
    return wm(z[:, lo:c], memory=mem[:, lo:c])[:, -1]


@torch.no_grad()
def rollout(wm: WorldModel, ctx: torch.Tensor, steps: int, window: int) -> torch.Tensor:
    old = wm.cfg.max_frames
    wm.cfg.max_frames = window  # WorldModel.rollout attends to the last cfg.max_frames frames
    try:
        return wm.rollout(ctx, steps)
    finally:
        wm.cfg.max_frames = old


@torch.no_grad()
def evaluate(wm: WorldModel, z_test: torch.Tensor, z_probe: torch.Tensor, clip_len: int, ro_steps: int = 8) -> dict:
    wm.eval()
    mse = lambda a, b: float((a - b).square().mean())  # noqa: E731
    out = {}
    n_tf = min(z_test.shape[1], wm.cfg.max_frames)
    tf = wm(z_test[:, :n_tf])  # tf[:, i] predicts frame i + 1 from frames 0..i
    for c in TF_CTX:
        if c < n_tf:
            out[f"test_tf_{c}"] = mse(tf[:, c - 1], z_test[:, c])
            out[f"copy_{c}"] = mse(z_test[:, c - 1], z_test[:, c])
    for c in WIN_CTX:
        if c < z_test.shape[1]:
            out[f"test_win_{c}"] = mse(windowed_next(wm, z_test, c, clip_len), z_test[:, c])
    tp = wm(z_probe)
    for c in TF_CTX:
        if c < z_probe.shape[1]:
            out[f"train_tf_{c}"] = mse(tp[:, c - 1], z_probe[:, c])
            out[f"train_copy_{c}"] = mse(z_probe[:, c - 1], z_probe[:, c])
    for c in (15, 42):
        if c + ro_steps <= z_test.shape[1]:
            gt = z_test[:, c:c + ro_steps]
            out[f"ro_abs_{c}"] = mse(rollout(wm, z_test[:, :c], ro_steps, wm.cfg.max_frames), gt)
            out[f"ro_win_{c}"] = mse(rollout(wm, z_test[:, :c], ro_steps, clip_len), gt)
            out[f"ro_copy_{c}"] = mse(z_test[:, c - 1:c].expand_as(gt), gt)
    wm.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mnist", default="/tmp/claude-0/s/896917236125/scratchpad/data/mnist")
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--train_frames", type=int, default=20)
    ap.add_argument("--n_test", type=int, default=48)
    ap.add_argument("--test_frames", type=int, default=83, help="42 context + 41 generated, as in the Colab run")
    ap.add_argument("--n_probe", type=int, default=64)
    ap.add_argument("--speed", type=float, nargs=2, default=(1.0, 2.0), help="pixels per frame at 32 px")
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--patch", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--max_frames", type=int, default=65)
    ap.add_argument("--clip_len", type=int, default=16)
    ap.add_argument("--no_flip", action="store_true")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--lr", type=float, nargs=2, default=(3e-4, 3e-5))
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ctx_noise", type=float, default=0.1)
    ap.add_argument("--rollout_k", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    logf = open(out / "log.jsonl", "a")

    dig_tr, dig_te = load_mnist_digits(args.mnist, True), load_mnist_digits(args.mnist, False)
    train = torch.from_numpy(moving_mnist(dig_tr, args.n_train, args.train_frames, speed=args.speed, seed=1))
    test = torch.from_numpy(moving_mnist(dig_te, args.n_test, args.test_frames, speed=args.speed, seed=2))
    zu = F.pixel_unshuffle(train.reshape(-1, 1, 32, 32), 4)
    mean, std = float(zu.mean()), float(zu.std())
    z_test = to_latents(test, mean, std)
    z_probe = to_latents(train[:args.n_probe], mean, std)

    cfg = WorldModelConfig(latent_channels=16, latent_size=8, patch=args.patch, dim=args.dim, depth=args.depth,
                           heads=args.heads, max_frames=args.max_frames, dropout=args.dropout)
    wm = WorldModel(cfg)
    print(f"params {count_params(wm) / 1e6:.2f}M; train {tuple(train.shape)}; test {tuple(test.shape)}", flush=True)
    opt = torch.optim.AdamW(wm.parameters(), lr=args.lr[0], betas=(0.9, 0.95), weight_decay=args.wd)
    gen = torch.Generator().manual_seed(args.seed)
    L, k = args.clip_len, args.rollout_k

    def log(rec):
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    log({"step": 0, "kind": "eval", **evaluate(wm, z_test, z_probe, L)})
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = cosine_interp(*args.lr, (step - 1) / args.steps) * min(1.0, step / args.warmup)
        set_optimizer_hparams(opt, lr=lr)
        z = to_latents(sample_clips(train, args.batch, L, not args.no_flip, gen), mean, std)
        sigma = torch.rand(z.shape[0], 1, 1, 1, 1, generator=gen) * args.ctx_noise
        z_in = z + sigma * torch.randn(z.shape, generator=gen)
        pred = wm(z_in)
        loss_tf = F.mse_loss(pred[:, :-1], z[:, 1:])
        loss = loss_tf
        loss_ro = torch.zeros(())
        if k > 0:
            br = max(1, int(args.batch * 0.25))
            seq, preds = z_in[:br, :L - k], []
            for _ in range(k):
                nxt = wm(seq)[:, -1:]
                preds.append(nxt)
                seq = torch.cat([seq, nxt], dim=1)
            loss_ro = F.mse_loss(torch.cat(preds, 1), z[:br, L - k:])
            loss = loss + 0.5 * loss_ro
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0))
        opt.step()
        if step % 50 == 0:
            log({"step": step, "kind": "train", "tf_mse": float(loss_tf), "rollout_mse": float(loss_ro),
                 "grad_norm": gn, "lr": lr, "s_per_step": (time.time() - t0) / step})
        if step % args.eval_every == 0 or step == args.steps:
            rec = evaluate(wm, z_test, z_probe, L)
            log({"step": step, "kind": "eval", **rec})
            print(f"step {step} {(time.time() - t0) / step:.2f}s/step tf15 {rec['test_tf_15']:.4f} "
                  f"tf42 {rec['test_tf_42']:.4f} win42 {rec['test_win_42']:.4f} copy {rec['copy_42']:.4f} "
                  f"train15 {rec['train_tf_15']:.4f}", flush=True)
    torch.save({"wm": wm.state_dict(), "cfg": vars(cfg), "mean": mean, "std": std}, out / "wm.pt")


if __name__ == "__main__":
    main()
