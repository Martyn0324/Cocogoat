"""Run from the repo root: PYTHONPATH=. python postmortem/bench/t5_mem.py

Saved activations per sample of the Task 5 world-model rollout (bf16 autocast, CPU), old loop vs KV cache,
with and without block checkpointing. Same meter as tests/test_world.py (unique storages kept for backward)."""
import torch
from cocogoat.models.world import WorldModel, WorldModelConfig

torch.set_num_threads(1)


def saved_bytes(fn):
    seen = {}

    def pack(t):
        s = t.untyped_storage()
        seen[(s.data_ptr(), s.nbytes())] = s.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, sum(seen.values())


torch.manual_seed(0)
wm = WorldModel(WorldModelConfig(latent_channels=16, latent_size=32, patch=2, dim=512, depth=8, heads=8,
                                 max_frames=7, cond_dim=768, noise_dim=16))
ctx = torch.randn(1, 4, 16, 32, 32)
c = torch.randn(1, 768)


def old_loop():
    seq, preds = ctx, []
    for _ in range(4):
        nxt = wm(seq[:, -7:], c)[:, -1:].float()
        preds.append(nxt)
        seq = torch.cat([seq, nxt], 1)
    return torch.cat(preds, 1)


for name, fn, ck in [("old loop, no checkpointing", old_loop, False),
                     ("KV cache, no checkpointing", lambda: wm.rollout_cached(ctx, 4, c, return_context=True)[0], False),
                     ("KV cache, checkpointing", lambda: wm.rollout_cached(ctx, 4, c, return_context=True)[0], True)]:
    wm.grad_checkpoint = ck
    with torch.autocast("cpu", torch.bfloat16):
        out, b = saved_bytes(fn)
    print(f"{name}: {b / 2**30:.3f} GiB saved per sample (output {tuple(out.shape)})", flush=True)
