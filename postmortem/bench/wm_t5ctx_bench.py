"""CPU check of the Task 5 world-model loss: are the outputs that start a generated video trained?

Task 5 trains the world model by self-forcing from ctx = 4 real frames (rollout of 4 steps; MSE anchor plus
critics on the 4 rolled-out frames), but generate() starts every video from ONE frame. Its first ctx - 1
predictions then come from outputs 0..ctx-2, which the rollout loss never reaches (tests/test_world.py
test_task5_trains_every_output_that_a_generated_video_uses). The fix adds the teacher-forced MSE of those
outputs (task5_world_gan.context_mse), which the context pass computes anyway.

This bench trains the same world model two ways on the slow-pan proxy of wm_pan_bench.py (MSE only: the
critics are left out, as the question is which outputs get any training signal):
  --ctx_loss 0  Task 5 as it was: MSE on the 4 rolled-out frames only
  --ctx_loss 1  the fix: + MSE of the context outputs
  --ctx_choices 1 2 3 4  each step draws the context length c from these and rolls out T - c frames (the same
                7 frame-passes), so the outputs that start a generated video are also trained on their own
                predictions, as generate() uses them
and scores them on unseen test shots under two protocols:
  eval  4 real frames, 4-step rollout (Task 5's periodic evaluation)
  gen   1 real frame, 7-step rollout (how generate() makes videos; Task 5 starts from G_img's frame)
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cocogoat.models.world import WorldModel, WorldModelConfig  # noqa: E402
from cocogoat.tasks.task5_world_gan import context_mse  # noqa: E402
from cocogoat.nn import count_params  # noqa: E402
from cocogoat.train.utils import cosine_interp, set_optimizer_hparams  # noqa: E402
from wm_pan_bench import gray, pan_shots, to_latents  # noqa: E402


@torch.no_grad()
def rollout_errors(wm, z, context, steps, batch=64):
    """Per-step MSE of a rollout of `steps` frames from the first `context` frames, and of copying frame c-1."""
    wm.eval()
    err = torch.zeros(steps)
    for i in range(0, len(z), batch):
        zb = z[i:i + batch]
        pred = wm.rollout_cached(zb[:, :context], steps)
        err += (pred - zb[:, context:context + steps]).square().mean(dim=(2, 3, 4)).sum(0)
    wm.train()
    copy = (z[:, context - 1:context] - z[:, context:context + steps]).square().mean(dim=(0, 2, 3, 4))
    return (err / len(z)).tolist(), copy.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="(N, 64, 64, 3) uint8 .npy")
    ap.add_argument("--ctx_loss", type=int, default=1)
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--train_frames", type=int, default=20)
    ap.add_argument("--speed", type=float, nargs=2, default=(0.1, 0.5))
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4)
    ap.add_argument("--roll", type=int, default=4)
    ap.add_argument("--ctx_choices", type=int, nargs="*", default=None,
                    help="draw the context length per step from these (clip length stays ctx + roll)")
    ap.add_argument("--ctx_noise", type=float, default=0.1, help="Task5Config.ctx_noise")
    ap.add_argument("--lr", type=float, nargs=2, default=(3e-4, 3e-5))
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    logf = open(out / "log.jsonl", "a")

    T = args.ctx + args.roll
    imgs = gray(np.load(args.data, mmap_mode="r")[: args.n_train].copy())
    test_imgs = gray(np.load(args.data, mmap_mode="r")[-args.n_test:].copy())
    train = pan_shots(imgs, args.train_frames, speed=args.speed, seed=1)
    test = pan_shots(test_imgs, T, speed=args.speed, seed=3)
    zu = F.pixel_unshuffle(train.reshape(-1, 1, 32, 32), 4)
    mean, std = float(zu.mean()), float(zu.std())
    z_train, z_test = to_latents(train, mean, std), to_latents(test, mean, std)

    cfg = WorldModelConfig(latent_channels=16, latent_size=8, patch=2, dim=args.dim, depth=args.depth,
                           heads=args.heads, max_frames=T - 1)  # Task 5: max_frames = ctx + roll - 1
    wm = WorldModel(cfg)
    print(f"params {count_params(wm) / 1e6:.2f}M; train {tuple(z_train.shape)}; ctx_loss {args.ctx_loss}",
          flush=True)
    opt = torch.optim.AdamW(wm.parameters(), lr=args.lr[0], betas=(0.9, 0.95), weight_decay=0.01)
    gen = torch.Generator().manual_seed(args.seed)

    def evaluate(step):
        ev, ev_copy = rollout_errors(wm, z_test, args.ctx, args.roll)
        g, g_copy = rollout_errors(wm, z_test, 1, T - 1)
        rec = {"step": step, "kind": "eval", "eval": ev, "eval_copy": ev_copy, "eval_mean": float(np.mean(ev)),
               "gen": g, "gen_copy": g_copy, "gen_mean": float(np.mean(g)),
               "gen_first3": float(np.mean(g[:args.ctx - 1]))}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(f"step {step} {(time.time() - t0) / max(step, 1):.2f}s/step eval {rec['eval_mean']:.4f} (copy "
              f"{np.mean(ev_copy):.4f}) gen {rec['gen_mean']:.4f} first3 {rec['gen_first3']:.4f} (copy "
              f"{np.mean(g_copy):.4f}, first3 {np.mean(g_copy[:args.ctx - 1]):.4f})", flush=True)
        return rec

    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            rec = evaluate(step)
        if step == args.steps:
            break
        lr = cosine_interp(*args.lr, step / args.steps) * min(1.0, (step + 1) / args.warmup)
        set_optimizer_hparams(opt, lr=lr)
        idx = torch.randint(0, len(z_train), (args.batch,), generator=gen)
        s0 = torch.randint(0, args.train_frames - T + 1, (args.batch,), generator=gen)
        z = torch.stack([z_train[i, s:s + T] for i, s in zip(idx.tolist(), s0.tolist())])
        c = args.ctx  # without --ctx_choices no extra random draw, so arms A and B are reproduced exactly
        if args.ctx_choices:
            c = args.ctx_choices[int(torch.randint(len(args.ctx_choices), (1,), generator=gen))]
        ctx_z = z[:, :c] + args.ctx_noise * torch.randn(z[:, :c].shape, generator=gen)
        preds, ctx_preds = wm.rollout_cached(ctx_z, T - c, return_context=True)
        extra = {"preds": preds, "target": z[:, c:], "ctx_preds": ctx_preds, "ctx_target": z[:, 1:c]}
        mse = (preds - extra["target"]).square().mean()
        mse_ctx = context_mse(extra)
        loss = mse + mse_ctx if args.ctx_loss else mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        if (step + 1) % 50 == 0:
            logf.write(json.dumps({"step": step + 1, "kind": "train", "mse": float(mse.detach()),
                                   "mse_ctx": float(mse_ctx.detach()), "lr": lr}) + "\n")
    (out / "result.json").write_text(json.dumps(rec, indent=1))
    print("result:", json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
