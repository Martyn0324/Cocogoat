"""Parameters and forward FLOPs per sample of every Task 5 component, with the real Task 5 configs (CPU, fp32).

Counts come from torch.utils.flop_counter.FlopCounterMode (matmul/conv FLOPs, 2 per multiply-add; elementwise ops
and attention softmax are not counted). Per-step costs of the world-GAN generator step follow from the call counts
in task5_world_gan.make_batch: one G_img sample, `roll` world-model calls on windows of ctx..ctx+roll-1 frames,
one 256 px decode of the G_img sample (with grad), one decode of a real frame (no grad), and the critics' passes.

The last lines are the decoder fine-tuning (img_real "pixels", dec_ft; the default since 2 January 2027), composed
as bench/task3_cost.py composes Task 3's (a backward pass = 2x its forward, an input gradient alone = 1x; an
estimate), and the activations its parts save for backward per sample (bf16 autocast, decoder blocks
checkpointed; the meter of t5_mem.py: unique storages kept for backward; random LPIPS weights, same layers).

Usage: python task5_cost.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cocogoat.models.gan2d import Discriminator  # noqa: E402
from cocogoat.models.latent_gan import LatentGenerator  # noqa: E402
from cocogoat.models.sr import SRNet  # noqa: E402
from cocogoat.models.vae import VAE  # noqa: E402
from cocogoat.losses.perceptual import PerceptualLoss  # noqa: E402
from cocogoat.models.world import WorldModel  # noqa: E402
from cocogoat.nn import count_params  # noqa: E402
from cocogoat.tasks.task5_world_gan import Task5Config  # noqa: E402


def gflops(fn) -> float:
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9


def saved_bytes(fn):
    seen = {}

    def pack(t):
        s = t.untyped_storage()
        seen[(s.data_ptr(), s.nbytes())] = s.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, sum(seen.values())


def decoder_ft_cost(cfg: Task5Config, vae: VAE, dec_gflops: float, enc_gflops: float):
    lp = PerceptualLoss("cpu", random_weights=True)  # the layers of LPIPS-VGG (random weights: no download)
    x = torch.rand(1, 3, cfg.low_res, cfg.low_res) * 2 - 1
    lp_gflops = gflops(lambda: lp(x, x))  # both frames through VGG
    removed = 2 * dec_gflops  # the no-grad decodes of real frames (critics' and generators' batches)
    added = (dec_gflops  # weight gradients of the generators' decode of the G_img sample
             + enc_gflops  # the anchor's posterior sample (no gradient)
             + 3 * dec_gflops + dec_gflops * cfg.grad_checkpoint  # anchor decode fwd + bwd (+ block recompute)
             + lp_gflops + 2 * lp_gflops / 2)  # LPIPS fwd on both frames; input gradient twice on one branch
    print(f"decoder fine-tuning per clip and step: -{removed:.1f} (real frames' decodes) +{added:.1f} (anchor, "
          f"decoder weight gradients) = {added - removed:+.1f} GFLOPs (LPIPS fwd {lp_gflops:.1f} on both frames)")
    vae.decoder.grad_checkpoint = cfg.grad_checkpoint
    z = vae.encode_normalized(x, sample=True)

    def gen_decode():  # the generators' decode of a G_img sample: its latent needs a gradient
        zi = z.clone().requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return vae.decode_normalized(zi).float()

    def anchor():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            x_rec = vae.decode_normalized(z).float()
        return (x_rec - x).abs().mean() + cfg.dec_lpips * lp(x_rec, x)

    rows = {}
    vae.decoder.requires_grad_(False)
    rows["generators' decode, decoder frozen"] = saved_bytes(gen_decode)[1]
    vae.decoder.requires_grad_(True)
    rows["generators' decode, decoder trains"] = saved_bytes(gen_decode)[1]
    rows["anchor: decode + L1 + LPIPS"] = saved_bytes(anchor)[1]  # built after the generators' graph is freed
    for k, v in rows.items():
        print(f"  saved for backward, {k:36s} {v / 2**20:7.1f} MiB per sample, "
              f"{v * cfg.batch / 2**30:5.2f} GiB at batch {cfg.batch}")


def main():
    torch.set_num_threads(1)
    cfg = Task5Config()
    vae = VAE(cfg.vae_stage.vae).eval()
    f = vae.cfg.downsample
    lc, ls = vae.cfg.latent_channels, cfg.low_res // f
    cfg.G_img.latent_channels, cfg.G_img.latent_size = lc, ls
    cfg.wm.latent_channels, cfg.wm.latent_size = lc, ls
    T = cfg.ctx + cfg.roll
    cfg.wm.max_frames = T - 1
    cfg.D_lat.resolution, cfg.D_lat.in_channels = ls, lc
    cfg.D_T.resolution, cfg.D_T.in_channels = ls, lc * cfg.window
    cfg.D_img.resolution = cfg.low_res
    G_img, G_wm = LatentGenerator(cfg.G_img).eval(), WorldModel(cfg.wm).eval()
    D_lat, D_img, D_T = Discriminator(cfg.D_lat).eval(), Discriminator(cfg.D_img).eval(), \
        Discriminator(cfg.D_T).eval()
    sr = SRNet(cfg.sr).eval()
    c = torch.randn(1, 768)
    z = torch.randn(1, lc, ls, ls)
    rows = {}
    rows["VAE encoder (256 px)"] = (count_params(vae.encoder), gflops(lambda: vae.encoder(torch.randn(1, 3, 256, 256))))
    rows["VAE decoder (256 px)"] = (count_params(vae.decoder), gflops(lambda: vae.decoder(z)))
    rows["G_img (first frame)"] = (count_params(G_img), gflops(
        lambda: G_img(torch.randn(1, lc, ls, ls), torch.randn(1, cfg.G_img.z_global_dim), c)))
    for t in range(1, T):
        rows[f"world model, {t}-frame window"] = (count_params(G_wm), gflops(
            lambda: G_wm(torch.randn(1, t, lc, ls, ls), c)))
    rows["D_lat"] = (count_params(D_lat), gflops(lambda: D_lat(z, c)))
    rows["D_img (256 px)"] = (count_params(D_img), gflops(lambda: D_img(torch.randn(1, 3, 256, 256), c)))
    rows["D_T"] = (count_params(D_T), gflops(lambda: D_T(torch.randn(1, lc * cfg.window, ls, ls), c)))
    # fully convolutional: FLOPs scale with the pixel count; measured at 64 -> 256 px (a 1024 px output needs
    # ~0.5 GB per fp32 activation of its 128-channel layers) and scaled by 16
    rows["SR x4 (256 -> 1024 px)"] = (count_params(sr), 16 * gflops(lambda: sr(torch.randn(1, 3, 64, 64))))
    for k, (p, g) in rows.items():
        print(f"{k:32s} {p / 1e6:7.2f}M params {g:9.1f} GFLOPs/sample")
    wm_step = sum(rows[f"world model, {t}-frame window"][1] for t in range(cfg.ctx, T))
    gen = rows["G_img (first frame)"][1] + wm_step + rows["VAE decoder (256 px)"][1]
    print(f"generator forward per clip (G_img + {cfg.roll} rollout calls + 1 decode): {gen:.1f} GFLOPs; "
          f"rollout share {wm_step / gen:.0%}")
    # inference: one frame of video = one world-model call on a (T-1)-frame window + decode + SR
    frame = rows[f"world model, {T - 1}-frame window"][1] + rows["VAE decoder (256 px)"][1] + \
        rows["SR x4 (256 -> 1024 px)"][1]
    print(f"inference per 1024 px video frame (window {T - 1}): {frame:.1f} GFLOPs "
          f"(world model {rows[f'world model, {T - 1}-frame window'][1] / frame:.0%}, decode "
          f"{rows['VAE decoder (256 px)'][1] / frame:.0%}, SR {rows['SR x4 (256 -> 1024 px)'][1] / frame:.0%})")
    decoder_ft_cost(cfg, vae, rows["VAE decoder (256 px)"][1], rows["VAE encoder (256 px)"][1])


if __name__ == "__main__":
    main()
