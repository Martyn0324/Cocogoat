"""CPU proxy for Task 2 in the regime where copying the last frame is a strong baseline (as on Shelter).

Shelter's held-out t+1 latent MSE for "copy the last frame" is 0.0197, about 2% of the latent variance: most
frames barely change. Moving MNIST (bench/wm_bench.py) is the opposite regime (copy ~0.95), so it cannot show a
model that is worse than copy. Here each sequence is one "shot": a slow camera pan (sub-pixel, bilinear) over one
anime image, grayscale 32 px, turned into 16x8x8 latents by pixel_unshuffle(4) (lossless) and normalised. Train,
validation and test shots use disjoint images, as Shelter's split puts unseen scenes in validation and test.
Default size: 256 training shots x 20 frames = 5,120 frames (Shelter: 5,130 frames in ~244 shots).

The training step is the fixed Task 2 one: cocogoat.tasks.task2_world.world_model_loss (teacher-forced MSE on
clip[:, :-1] + 3-step self-rollout on 25% of the batch); training only ever supervises temporal positions 0..14.
With --max_frames 65 (the Colab run's value) one trained model is scored two ways, so the comparison has no seed
noise:
  abs  WorldModel.rollout with the trained max_frames: a 42-frame context sits at absolute positions 0..41, as in
       the Colab evaluation (positions 15.. untrained)
  win  the same model with the attention window cut to clip_len - 1 frames (older frames reach it through the
       EMA memory): what the fixed pipeline does (max_frames = clip_len - 1)
The checkpoint with the best validation t+1 MSE (win) is scored on the test shots; the final model is scored too.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cocogoat.models.world import WorldModel, WorldModelConfig  # noqa: E402
from cocogoat.nn import count_params  # noqa: E402
from cocogoat.tasks.task2_world import Task2Config, world_model_loss  # noqa: E402
from cocogoat.train.utils import cosine_interp, set_optimizer_hparams  # noqa: E402


def gray(images_u8: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, H, W) float32 luminance in [0, 1]."""
    x = torch.from_numpy(images_u8).float() / 255
    return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114


def pan_shots(images: torch.Tensor, frames: int, crop: int = 40, size: int = 32, speed=(0.1, 0.5),
              seed: int = 0) -> torch.Tensor:
    """One shot per image: a crop window of `crop` px drifting at constant velocity (px/frame at the image's
    resolution, bouncing at the borders), resampled to `size` px. Returns (N, frames, size, size)."""
    g = torch.Generator().manual_seed(seed)
    n, h, w = images.shape
    lim = torch.tensor([h - crop, w - crop], dtype=torch.float32)
    pos = torch.rand(n, 2, generator=g) * lim
    ang = torch.rand(n, generator=g) * 2 * np.pi
    spd = speed[0] + torch.rand(n, generator=g) * (speed[1] - speed[0])
    vel = torch.stack([ang.sin(), ang.cos()], 1) * spd[:, None]
    out = torch.empty(n, frames, size, size)
    for t in range(frames):
        # affine_grid maps output coords in [-1, 1] to input coords in [-1, 1] (align_corners=False)
        cy = (pos[:, 0] + crop / 2) / h * 2 - 1
        cx = (pos[:, 1] + crop / 2) / w * 2 - 1
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0], theta[:, 1, 1] = crop / w, crop / h
        theta[:, 0, 2], theta[:, 1, 2] = cx, cy
        grid = F.affine_grid(theta, (n, 1, size, size), align_corners=False)
        out[:, t] = F.grid_sample(images[:, None], grid, mode="bilinear", align_corners=False)[:, 0]
        pos = pos + vel
        lo, hi = pos < 0, pos > lim
        pos = torch.where(lo, -pos, torch.where(hi, 2 * lim - pos, pos))
        vel = torch.where(lo | hi, -vel, vel)
    return out


def to_latents(frames: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    b, t, h, w = frames.shape
    z = F.pixel_unshuffle(frames.reshape(b * t, 1, h, w), 4)
    return ((z - mean) / std).view(b, t, *z.shape[1:])


class window:
    """Temporarily set the attention window WorldModel.rollout uses (cfg.max_frames), in eval mode."""

    def __init__(self, wm, frames):
        self.wm, self.frames = wm, frames

    def __enter__(self):
        self.keep, self.mode = self.wm.cfg.max_frames, self.wm.training
        self.wm.cfg.max_frames = self.frames
        self.wm.eval()

    def __exit__(self, *exc):
        self.wm.cfg.max_frames = self.keep
        self.wm.train(self.mode)


@torch.no_grad()
def next_frame_mse(wm, z, contexts, frames, batch=64):
    """Held-out t+1 MSE after c real frames, attention window `frames` (EMA memory over the full history)."""
    out = {}
    with window(wm, frames):
        for c in contexts:
            p = torch.cat([wm.rollout(z[i:i + batch, :c], 1) for i in range(0, len(z), batch)])
            out[f"t1_c{c}"] = float((p[:, 0] - z[:, c]).square().mean())
            out[f"copy_c{c}"] = float((z[:, c - 1] - z[:, c]).square().mean())
    return out


@torch.no_grad()
def rollout_mse(wm, z, context, horizon, frames, batch=64):
    with window(wm, frames):
        p = torch.cat([wm.rollout(z[i:i + batch, :context], horizon) for i in range(0, len(z), batch)])
    gt = z[:, context:context + horizon]
    err = (p - gt).square().mean(dim=(0, 2, 3, 4))
    cerr = (z[:, context - 1:context] - gt).square().mean(dim=(0, 2, 3, 4))
    return {"ro_t1": float(err[0]), "ro_mean": float(err.mean()), "ro_copy_t1": float(cerr[0]),
            "ro_copy_mean": float(cerr.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="(N, 64, 64, 3) uint8 .npy")
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--n_val", type=int, default=64)
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--train_frames", type=int, default=20)
    ap.add_argument("--test_frames", type=int, default=84, help="42 context + 41 rollout frames (Colab protocol)")
    ap.add_argument("--speed", type=float, nargs=2, default=(0.1, 0.5))
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--patch", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--clip_len", type=int, default=16)
    ap.add_argument("--max_frames", type=int, default=0, help="0: clip_len - 1 (the fix); 65: the Colab run")
    ap.add_argument("--n_roll", type=int, default=128, help="test shots for the final 41-step rollouts")
    ap.add_argument("--xflip", type=int, default=1)
    ap.add_argument("--time_reverse", type=float, default=0.0, help="probability of playing a training clip backwards")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--lr", type=float, nargs=2, default=(3e-4, 3e-5))
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ctx_noise", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop_after", type=int, default=-1, help="tests: exit after this step's evaluation (resume check)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    logf = open(out / "log.jsonl", "a")

    imgs = gray(np.load(args.data, mmap_mode="r")[: args.n_train + args.n_val].copy())
    test_imgs = gray(np.load(args.data, mmap_mode="r")[-args.n_test:].copy())
    train = pan_shots(imgs[: args.n_train], args.train_frames, speed=args.speed, seed=1)
    val = pan_shots(imgs[args.n_train:], args.test_frames, speed=args.speed, seed=2)
    test = pan_shots(test_imgs, args.test_frames, speed=args.speed, seed=3)
    zu = F.pixel_unshuffle(train.reshape(-1, 1, 32, 32), 4)
    mean, std = float(zu.mean()), float(zu.std())
    z_train, z_val, z_test = (to_latents(x, mean, std) for x in (train, val, test))

    t2 = Task2Config()
    t2.clip_len, t2.amp = args.clip_len, False
    cfg = WorldModelConfig(latent_channels=16, latent_size=8, patch=args.patch, dim=args.dim, depth=args.depth,
                           heads=args.heads, max_frames=args.max_frames or args.clip_len - 1, dropout=args.dropout)
    wm = WorldModel(cfg)
    print(f"params {count_params(wm) / 1e6:.2f}M; train {tuple(z_train.shape)}; copy t1 (test, c15) "
          f"{float((z_test[:, 14] - z_test[:, 15]).square().mean()):.4f}", flush=True)
    opt = torch.optim.AdamW(wm.parameters(), lr=args.lr[0], betas=(0.9, 0.95), weight_decay=args.wd)
    gen = torch.Generator().manual_seed(args.seed)
    L = args.clip_len
    cpu = torch.device("cpu")
    win, trained = L - 1, cfg.max_frames
    val_ctx, test_ctx = (8, 15, 24, 42), (8, 15, 24, 42)
    abs_ctx = tuple(c for c in test_ctx if win < c <= trained)  # contexts where the two protocols differ

    def log(rec):
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    def evaluate(step):
        v = next_frame_mse(wm, z_val, val_ctx, win)
        score = float(np.mean([v[f"t1_c{c}"] for c in val_ctx]))
        rec = {"step": step, "kind": "eval", "val_t1": score,
               "val_copy": float(np.mean([v[f"copy_c{c}"] for c in val_ctx])),
               **{f"test_win_{k}": x for k, x in next_frame_mse(wm, z_test, test_ctx, win).items()},
               **{f"test_abs_{k}": x for k, x in next_frame_mse(wm, z_test, abs_ctx, trained).items()
                  if k.startswith("t1")},
               "train_t1_c15": next_frame_mse(wm, z_train[:64], (15,), win)["t1_c15"]}
        log(rec)
        return rec

    best = {"val_t1": float("inf")}
    best_state = None
    ck, start, resumed_at = out / "resume.pt", 0, -1
    if ck.exists():  # resume after an interrupted run (worker restarts kill background jobs)
        st = torch.load(ck, map_location="cpu", weights_only=False)
        wm.load_state_dict(st["wm"])
        opt.load_state_dict(st["opt"])
        gen.set_state(st["gen"])
        torch.set_rng_state(st["rng"])
        best, best_state, rec, start = st["best"], st["best_state"], st["rec"], st["step"]
        resumed_at = start
        print(f"resumed at step {start} (its evaluation is in the log already)", flush=True)
    t0 = time.time()
    for step in range(start, args.steps + 1):
        if (step % args.eval_every == 0 or step == args.steps) and step != resumed_at:
            rec = evaluate(step)
            if rec["val_t1"] < best["val_t1"]:
                best, best_state = rec, copy.deepcopy(wm.state_dict())
            torch.save({"wm": wm.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                        "rng": torch.get_rng_state(), "best": best, "best_state": best_state, "rec": rec,
                        "step": step}, ck)  # state before this step's update
            if step == args.stop_after:
                return
            a42 = rec.get("test_abs_t1_c42", float("nan"))
            print(f"step {step} {(time.time() - t0) / max(step, 1):.2f}s/step val {rec['val_t1']:.4f} (copy "
                  f"{rec['val_copy']:.4f}) test c42 win {rec['test_win_t1_c42']:.4f} abs {a42:.4f} (copy "
                  f"{rec['test_win_copy_c42']:.4f}) train c15 {rec['train_t1_c15']:.4f}", flush=True)
        if step == args.steps:
            break
        lr = cosine_interp(*args.lr, step / args.steps) * min(1.0, (step + 1) / args.warmup)
        set_optimizer_hparams(opt, lr=lr)
        idx = torch.randint(0, len(z_train), (args.batch,), generator=gen)
        s0 = torch.randint(0, args.train_frames - L + 1, (args.batch,), generator=gen)
        z = torch.stack([z_train[i, s:s + L] for i, s in zip(idx.tolist(), s0.tolist())])
        if args.xflip:  # pixel x-flip of the shot = flip of the latent grid with the 4x4 sub-pixel blocks mirrored
            f = torch.rand(args.batch, generator=gen) < 0.5
            zf = z.reshape(args.batch, L, 4, 4, 8, 8).flip(3).flip(5).reshape(z.shape)
            z = torch.where(f[:, None, None, None, None], zf, z)
        if args.time_reverse > 0:
            r = torch.rand(args.batch, generator=gen) < args.time_reverse
            z = torch.where(r[:, None, None, None, None], z.flip(1), z)
        sigma = torch.rand(z.shape[0], 1, 1, 1, 1, generator=gen) * args.ctx_noise
        z_in = z + sigma * torch.randn(z.shape, generator=gen)
        loss, stats = world_model_loss(t2, wm, z, z_in, cpu)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        if (step + 1) % 50 == 0:
            log({"step": step + 1, "kind": "train", **stats, "lr": lr, "s_per_step": (time.time() - t0) / (step + 1)})

    zr, h = z_test[: args.n_roll], args.test_frames - 42  # Colab protocol: 42 context frames, 41-step rollout
    final = {"final": {k: v for k, v in rec.items() if k.startswith(("test_", "val_"))},
             "final_roll_win": rollout_mse(wm, zr, 42, h, win)}
    if trained > win:
        final["final_roll_abs"] = rollout_mse(wm, zr, 42, h, trained)
    torch.save({"wm": wm.state_dict(), "cfg": vars(cfg), "mean": mean, "std": std}, out / "wm_final.pt")
    wm.load_state_dict(best_state)
    final["best_step"] = best["step"]
    final["best"] = {k: v for k, v in best.items() if k.startswith(("test_", "val_"))}
    final["best_roll_win"] = rollout_mse(wm, zr, 42, h, win)
    (out / "result.json").write_text(json.dumps(final, indent=1))
    torch.save({"wm": best_state, "cfg": vars(cfg), "mean": mean, "std": std}, out / "wm_best.pt")
    print("result:", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
