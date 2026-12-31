"""CPU proxy for the Task 4 super-resolution stage: is the SR network's capacity the bottleneck?

4x SR of anime faces 16 -> 64 px with the project's SRNet and its degrade() pipeline, L1 + LPIPS(VGG),
AdamW, fixed number of steps. Reports held-out PSNR / LPIPS for the network and for bicubic upsampling, and the
periodic-pattern ratios (metrics.artifacts.seam_ratio at 2 and 4 px cells; real images ~1.0) of SR, bicubic and real
images. --up picks SRConfig.up; the training stream is reseeded after the network is built, so arms that differ
only in --up see the same batches and degradations.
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

sys.path.insert(0, "/home/user/Cocogoat")

from cocogoat.losses.perceptual import PerceptualLoss  # noqa: E402
from cocogoat.metrics.artifacts import seam_ratio  # noqa: E402
from cocogoat.metrics.video import psnr  # noqa: E402
from cocogoat.models.sr import SRConfig, SRNet, degrade  # noqa: E402
from cocogoat.nn import count_params  # noqa: E402
from cocogoat.train.utils import cosine_interp, set_optimizer_hparams  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/claude-0/s/371080440901/scratchpad/data/anime64.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--hr_channels", type=int, default=64)
    ap.add_argument("--hr_blocks", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, nargs=2, default=(2e-4, 2e-5))
    ap.add_argument("--lpips", type=float, default=1.0)
    ap.add_argument("--degrade", type=int, default=1)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--up", default="subpixel", choices=("subpixel", "resize"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    logf = open(out / "log.jsonl", "a")

    u8 = torch.from_numpy(np.load(args.data)).permute(0, 3, 1, 2)
    to_f = lambda t: t.float() / 127.5 - 1  # noqa: E731
    hr_test, train_u8 = to_f(u8[-args.n_test:]), u8[:-args.n_test]
    down = lambda x: F.interpolate(x, scale_factor=0.25, mode="bicubic", antialias=True, align_corners=False)  # noqa
    lr_test = down(hr_test).clamp(-1, 1)  # clean held-out LR (metrics on the clean task)

    net = SRNet(SRConfig(scale=4, channels=args.channels, blocks=args.blocks, hr_channels=args.hr_channels,
                         hr_blocks=args.hr_blocks, up=args.up))
    torch.manual_seed(1)  # the training stream no longer depends on how many random numbers the init used
    lp = PerceptualLoss("cpu")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr[0], betas=(0.9, 0.99), weight_decay=0.0)
    print(f"SRNet {count_params(net) / 1e6:.2f}M params", flush=True)

    @torch.no_grad()
    def evaluate(step):
        net.eval()
        sr = torch.cat([net(lr_test[i:i + 250]).clamp(-1, 1) for i in range(0, len(lr_test), 250)])
        bic = F.interpolate(lr_test, scale_factor=4, mode="bicubic", align_corners=False).clamp(-1, 1)
        net.train()
        lps = lambda a: float(np.mean([lp(a[i:i + 250], hr_test[i:i + 250]).item() for i in range(0, len(a), 250)]))  # noqa
        seams = {f"{name}_c{c}": [round(v, 4) for v in seam_ratio(x, c).values()]
                 for name, x in (("sr", sr), ("bic", bic), ("real", hr_test)) for c in (2, 4)}
        return dict(step=step, psnr=psnr(sr, hr_test).mean().item(), psnr_bicubic=psnr(bic, hr_test).mean().item(),
                    lpips=lps(sr), lpips_bicubic=lps(bic), params_m=count_params(net) / 1e6, **seams)

    t0, hist = time.time(), []
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            rec = evaluate(step)
            if hist:
                rec.update({k: float(np.mean([h[k] for h in hist])) for k in hist[0]})
            rec["elapsed"] = time.time() - t0
            hist = []
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
            if step == args.steps:
                torch.save({"net": net.state_dict(), "args": vars(args)}, out / "final.pt")
                break
        set_optimizer_hparams(opt, lr=cosine_interp(*args.lr, step / args.steps))
        hr = to_f(train_u8[torch.randint(0, len(train_u8), (args.batch,))])
        flip = torch.rand(args.batch) < 0.5
        hr = torch.where(flip[:, None, None, None], hr.flip(3), hr)
        lr = degrade(hr, 4) if args.degrade else down(hr).clamp(-1, 1)
        sr = net(lr)
        l1 = (sr - hr).abs().mean()
        lpv = lp(sr, hr)
        loss = l1 + args.lpips * lpv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        hist.append({"l1": l1.item(), "lp": lpv.item()})


if __name__ == "__main__":
    main()
