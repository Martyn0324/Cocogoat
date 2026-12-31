"""Post-hoc evaluation of wm_bench runs: which temporal positions the predictions come from.

Training on 16-frame clips supervises outputs 0..14 only (loss on pred[:, :-1]), so pos_t rows 15.. never get a
gradient. This script re-evaluates a finished run (wm.pt) on more held-out sequences and compares, for the same
model and the same target frames:
  tf_c      next frame from c context frames at absolute positions 0..c-1 (prediction from position c-1)
  w15_c     the same, attention cut to the last 15 frames (positions 0..14, all trained); EMA memory over all c
  w16_c     window 16 (prediction from position 15, untrained), the window wm_bench logged as test_win
  copy_c    repeat frame c-1
and 41-step rollouts from 42 real frames (the Colab protocol) with window 65 (Colab) vs window 15.

Usage: python wm_posthoc.py RUN_DIR [RUN_DIR ...] [--n_test 256] [--n_roll 128]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).parent))

from wm_bench import moving_mnist, to_latents  # noqa: E402

from cocogoat.data.video import load_mnist_digits  # noqa: E402
from cocogoat.models.world import WorldModel, WorldModelConfig, ema_memory  # noqa: E402

CTX = (8, 15, 16, 24, 42, 64)


@torch.no_grad()
def windowed_next(wm, z, c, window):
    mem = ema_memory(z[:, :c], wm.cfg.ema_decays)
    lo = max(0, c - window)
    return wm(z[:, lo:c], memory=mem[:, lo:c])[:, -1]


@torch.no_grad()
def rollout(wm, ctx, steps, window):
    old = wm.cfg.max_frames
    wm.cfg.max_frames = window
    try:
        return wm.rollout(ctx, steps)
    finally:
        wm.cfg.max_frames = old


def batched(fn, z, bs):
    return torch.cat([fn(z[i:i + bs]) for i in range(0, len(z), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--mnist", default="/tmp/claude-0/s/896917236125/scratchpad/data/mnist")
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--n_roll", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)  # evaluation only (the teacher-forced pass would otherwise keep its graphs)
    dig_te = load_mnist_digits(a.mnist, False)
    for run in map(Path, a.runs):
        args = json.loads((run / "args.json").read_text())
        st = torch.load(run / "wm.pt", weights_only=False)
        cfg = WorldModelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in st["cfg"].items()})
        wm = WorldModel(cfg)
        wm.load_state_dict(st["wm"])
        wm.eval()
        test = torch.from_numpy(moving_mnist(dig_te, a.n_test, args["test_frames"], speed=args["speed"], seed=2))
        z = to_latents(test, st["mean"], st["std"])
        mse = lambda p, t: float((p - t).square().mean())  # noqa: E731
        n_tf = min(z.shape[1], cfg.max_frames)
        tf = batched(lambda b: wm(b[:, :n_tf]), z, a.batch)
        out = {"run": run.name, "n_test": a.n_test}
        for c in CTX:
            if c < n_tf:
                out[f"tf_{c}"] = mse(tf[:, c - 1], z[:, c])
            out[f"copy_{c}"] = mse(z[:, c - 1], z[:, c])
            for w in (15, 16):
                out[f"w{w}_{c}"] = mse(batched(lambda b: windowed_next(wm, b, c, w), z, a.batch), z[:, c])
        zr = z[:a.n_roll]
        c, h = 42, min(41, z.shape[1] - 42)
        gt = zr[:, c:c + h]
        for w in (cfg.max_frames, 15):
            pred = batched(lambda b: rollout(wm, b[:, :c], h, w), zr, a.batch)
            err = (pred - gt).square().mean(dim=(0, 2, 3, 4))
            out[f"ro{w}_t1"], out[f"ro{w}_mean"] = float(err[0]), float(err.mean())
        cerr = (zr[:, c - 1:c] - gt).square().mean(dim=(0, 2, 3, 4))
        out["rocopy_t1"], out["rocopy_mean"] = float(cerr[0]), float(cerr.mean())
        (run / "posthoc.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
