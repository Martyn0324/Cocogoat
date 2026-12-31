"""Cost breakdown of one Task 5 VAE training step (256 px), per image: matmul/conv FLOPs and CPU time.

The VAE caps every Task 5 frame, and its budget buys few steps (1.83 it/s, 1.27 it/s once the critic starts; 7.5k
steps in 1.5 h). This script shows where the step's compute goes: the VAE itself, the LPIPS-VGG loss, the EQ term,
the generator's adversarial pass, and the critic's step (with and without its lazy R1/R2 pass).

FLOPs (torch.utils.flop_counter formulas, with convolution backward corrected for groups) count matmuls and
convolutions, forward and backward, and do not depend on the hardware. They leave out normalisations and
activations, which cost memory bandwidth on a GPU, so GPU time shares can differ from both columns. CPU times are
medians of a few repeats on one thread.

    PYTHONPATH=. python postmortem/bench/vae_cost.py [--batch 2] [--repeats 3]
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import conv_flop_count, flop_registry

from cocogoat.losses.perceptual import PerceptualLoss
from cocogoat.models.gan2d import Discriminator
from cocogoat.models.vae import VAE
from cocogoat.tasks.task3_latent_gan import _vae_stage_defaults
from cocogoat.tasks.task5_world_gan import _vae_stage
from cocogoat.losses import rpgan_g_loss
from cocogoat.tasks.task1_gan64 import PixelCritic
from cocogoat.tasks.task2_world import adaptive_weight
from cocogoat.train.adversarial import AdversarialTrainer, CriticSlot, make_adam


def conv_backward_flops(grad_out, x, w, _bias, _stride, _padding, _dilation, transposed, _output_padding, _groups,
                        output_mask) -> int:
    """Each requested gradient (input, weight) of a convolution costs the forward pass's multiply-adds. torch's own
    formula (torch 2.16, flop_counter.conv_backward_flop) leaves `groups` out of the weight gradient, so it counts a
    depthwise convolution's weight gradient C times over (C = channels); the VAE and critics are full of them."""
    fwd = conv_flop_count(list(x.shape), list(w.shape), list(grad_out.shape), transposed)
    return fwd * (int(output_mask[0]) + int(output_mask[1]))


class FlopCount(TorchDispatchMode):
    """Matmul/conv FLOPs of everything run inside it: torch's per-op formulas, except convolution backward (above).
    FlopCounterMode itself tracks modules with backward hooks, which fail inside the critic's R1/R2 autograd.grad."""

    def __init__(self):
        super().__init__()
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if func._overloadpacket is torch.ops.aten.convolution_backward:
            self.total += conv_backward_flops(*args[:11])
        else:
            formula = flop_registry.get(func._overloadpacket)
            if formula is not None:
                self.total += formula(*args, **kwargs, out_val=out)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--up", default=None, help="VAEConfig.up (default: the stage's)")
    ap.add_argument("--task", type=int, default=5, choices=(3, 5), help="whose VAE stage config (Task 3: 64 px)")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    cfg = _vae_stage() if args.task == 5 else _vae_stage_defaults()
    if args.up:
        cfg.vae.up = args.up
    cfg.resolution = args.res
    vae = VAE(cfg.vae)
    cfg.vae_D.resolution = args.res
    D = Discriminator(cfg.vae_D)
    lpips = PerceptualLoss("cpu", random_weights=True)  # same architecture and FLOPs as the calibrated network
    critic = PixelCritic(D, "translation,cutout", 0.3)
    trainer = AdversarialTrainer([CriticSlot("vaeD", critic, make_adam(D.parameters(), 1e-4, 0.99),
                                             gamma=cfg.vae_gamma)], torch.device("cpu"), amp=False, reg_every=4)
    x = torch.rand(args.batch, 3, args.res, args.res) * 2 - 1

    def vae_part():
        x_rec, mean, logvar, z = vae(x)
        (x - x_rec).abs().mean().backward()
        return x_rec.detach(), z.detach()

    x_rec, z = vae_part()

    def lpips_part():
        xr = x_rec.clone().requires_grad_(True)
        lpips(xr, x).backward()

    def eq_part():  # EQ-VAE term: decode the 2x-downscaled latent, compare with the 2x-downscaled image
        x_half = vae.decode(F.avg_pool2d(z.requires_grad_(False), 2))
        target = F.interpolate(x, scale_factor=0.5, mode="bilinear", antialias=True, align_corners=False)
        ((x_half - target).abs().mean() + lpips(x_half, target)).backward()

    def g_adv_part():  # generator side: the critic scores real (no grad) and reconstructed frames
        for p in D.parameters():
            p.requires_grad_(False)
        xr = x_rec.clone().requires_grad_(True)
        lr_ = D(critic.encode({"img": x})["img"]).detach()
        lf_ = D(critic.encode({"img": xr})["img"])
        rpgan_g_loss(lr_, lf_).backward()
        for p in D.parameters():
            p.requires_grad_(True)

    def d_part(step):
        trainer.d_step({"img": x}, {"img": x_rec}, None, step)

    # adaptive_weight (VQGAN) takes the gradients of the reconstruction loss and of the adversarial loss at the
    # decoder's last layer: two extra backward passes per step once the critic is on, through LPIPS-VGG and
    # through the critic (input gradients only), on top of loss.backward(). The forward graph is built once here
    # (its cost is in the parts above); the part below counts only the two autograd.grad calls. Neither gradient
    # passes the decoder's last layer, so only that layer is in the graph (the rest would only hold memory).
    for p_ in D.parameters():
        p_.requires_grad_(False)
    last_in = {}
    hook = vae.decoder.out.register_forward_hook(lambda m, inp, out: last_in.__setitem__("a", inp[0].detach()))
    with torch.no_grad():
        vae(x)
    hook.remove()
    x_rec_g = vae.decoder.out(last_in["a"])
    nll_g = (x - x_rec_g).abs().mean() + cfg.lpips_weight * lpips(x_rec_g, x)
    g_adv_g = rpgan_g_loss(D(critic.encode({"img": x})["img"]).detach(), D(critic.encode({"img": x_rec_g})["img"]))
    for p_ in D.parameters():
        p_.requires_grad_(True)

    def adaptive_part():
        adaptive_weight(nll_g, g_adv_g, vae.decoder.out.weight)

    # train_vae now uses vae_backward: each loss's gradient at x_rec is taken once, as part of the backward pass
    # the step needs anyway, and the two last-layer gradients follow from those through the last layer alone.
    # So its only extra work is the part below (the same weight and gradients: test_world.py).
    d_nll_g = torch.autograd.grad(nll_g, x_rec_g, retain_graph=True)[0]
    d_adv_g = torch.autograd.grad(g_adv_g, x_rec_g, retain_graph=True)[0]

    def adaptive_from_xrec_part():
        torch.autograd.grad(x_rec_g, vae.decoder.out.weight, d_nll_g, retain_graph=True)
        torch.autograd.grad(x_rec_g, vae.decoder.out.weight, d_adv_g, retain_graph=True)

    parts = [("VAE fwd+bwd", vae_part, 1.0), ("LPIPS-VGG (x_rec, x)", lpips_part, 1.0),
             (f"EQ term (x eq_prob {cfg.eq_prob})", eq_part, cfg.eq_prob),
             ("G adversarial pass", g_adv_part, 1.0),
             ("adaptive weight (2 grads)", adaptive_part, 1.0),
             ("  same, vae_backward (now)", adaptive_from_xrec_part, 0.0),
             ("critic step, no reg", lambda: d_part(1), 1.0 - 1.0 / 4),
             ("critic step + R1/R2", lambda: d_part(4), 1.0 / 4)]
    rows = []
    for name, fn, weight in parts:
        with FlopCount() as fc:
            fn()
        flops = fc.total / args.batch
        times = []
        for _ in range(args.repeats):
            t = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t) / args.batch)
        rows.append((name, weight, flops, statistics.median(times)))
        vae.zero_grad(set_to_none=True)
    new_row = "  same, vae_backward (now)"
    pre = [r for r in rows if not r[0].startswith(("G adv", "adaptive", "critic", new_row))]
    old = [r for r in rows if r[0] != new_row]
    now = [(n, 1.0 if n == new_row else w, f, t) for n, w, f, t in rows if not n.startswith("adaptive")]
    for label, sel in (("before the critic starts", pre), ("after (critic on), adaptive_weight + loss.backward()", old),
                       ("after (critic on), vae_backward (train_vae now)", now)):
        tf = sum(w * f for _, w, f, _ in sel)
        tt = sum(w * t for _, w, _, t in sel)
        print(f"\n== {label}: {tf / 1e9:.1f} GFLOP and {tt:.2f} s CPU per image (weighted by how often each runs)")
        for name, w, f, t in sel:
            print(f"  {name:28s} {f / 1e9:7.1f} GFLOP x{w:.2f} = {100 * w * f / tf:5.1f}%   "
                  f"CPU {t:6.2f} s x{w:.2f} = {100 * w * t / tt:5.1f}%")


if __name__ == "__main__":
    main()
