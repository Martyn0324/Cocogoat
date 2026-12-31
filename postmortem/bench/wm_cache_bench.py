"""Time and count FLOPs of the Task 5 world-model rollout (ctx 4, roll 4) with full recompute vs the KV cache.

Real Task 5 world-model config (dim 512, depth 8, 32x32x16 latents, patch 2, noise_dim 16, cond 768), batch 1,
CPU fp32, one thread, no grad. Usage: python wm_cache_bench.py [--reps 2]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cocogoat.models.world import WorldModel  # noqa: E402
from cocogoat.tasks.task5_world_gan import Task5Config  # noqa: E402


def recompute(wm, ctx, steps, c, noise):
    seq, preds = ctx, []
    for _ in range(steps):
        nxt = wm(seq, c, noise=noise[:, :seq.shape[1]])[:, -1:]
        preds.append(nxt)
        seq = torch.cat([seq, nxt], dim=1)
    return torch.cat(preds, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(1)
    cfg = Task5Config()
    wcfg = cfg.wm
    wcfg.max_frames = cfg.ctx + cfg.roll - 1
    torch.manual_seed(0)
    wm = WorldModel(wcfg).eval()
    with torch.no_grad():  # off the zero-initialised head and adaLN gates (an untrained model just copies)
        for p in wm.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    ctx = torch.randn(1, cfg.ctx, wcfg.latent_channels, wcfg.latent_size, wcfg.latent_size)
    c = torch.randn(1, wcfg.cond_dim)
    noise = torch.randn(1, cfg.ctx + cfg.roll - 1, wm.n_tokens, wcfg.noise_dim)
    res = {}
    with torch.no_grad():
        for name, fn in (("recompute", lambda: recompute(wm, ctx, cfg.roll, c, noise)),
                         ("kv_cache", lambda: wm.rollout_cached(ctx, cfg.roll, c, noise))):
            with FlopCounterMode(display=False) as fc:
                out = fn()
            ts = []
            for _ in range(a.reps):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            res[name] = (fc.get_total_flops() / 1e9, min(ts), out)
    for k, (g, t, _) in res.items():
        print(f"{k:10s} {g:7.1f} GFLOPs {t:6.2f} s")
    print(f"max |difference| {float((res['recompute'][2] - res['kv_cache'][2]).abs().max()):.2e}; "
          f"FLOPs x{res['recompute'][0] / res['kv_cache'][0]:.2f} fewer, time x{res['recompute'][1] / res['kv_cache'][1]:.2f}")


if __name__ == "__main__":
    main()
