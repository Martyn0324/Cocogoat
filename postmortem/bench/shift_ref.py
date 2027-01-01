"""Scale for the world model's latent errors on the Task 5 rehearsal bench (bench/t5_mse_only.py).

The bench's coloured Moving MNIST is deterministic (cocogoat.data.video.colored_moving_mnist: constant speed,
elastic bounces; positions rounded to whole pixels), so a perfect predictor is only unsure of sub-pixel position.
This prints, on the bench's held-out clips (MNIST-test digits, seed 1, context 4 + 8 future frames), the latent MSE
of copying the last context frame (must equal the bench's hold_copy: checks the replication) and of the true
future frames shifted by 1 or 2 px in a random direction (zero fill): the error of a prediction whose digits are
that far off. Latents: the rehearsal VAE's normalised posterior means, as in the bench.

Usage (repo root): PYTHONPATH=. python postmortem/bench/shift_ref.py --run <rehearsal --out> --mnist DIR
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from cocogoat.data.video import ClipBank, colored_moving_mnist, load_mnist_digits
from cocogoat.models.vae import load_vae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the rehearsal's --out (reads vae/vae.pt)")
    ap.add_argument("--mnist", required=True)
    ap.add_argument("--hold", type=int, default=40)
    ap.add_argument("--frames", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(1)
    clips = colored_moving_mnist(load_mnist_digits(a.mnist, False), a.hold, a.frames, 64, 2, seed=1)[:, :12]
    vae = load_vae(Path(a.run) / "vae" / "vae.pt", torch.device("cpu")).requires_grad_(False).eval()

    def enc(c):
        x = ClipBank.to_float(torch.from_numpy(np.ascontiguousarray(c)).reshape(-1, 64, 64, 3).permute(0, 3, 1, 2))
        with torch.no_grad():
            z = vae.encode_normalized(x).float()
        return z.view(c.shape[0], c.shape[1], *z.shape[1:])

    z = enc(clips)
    print("copy t1..t8", [round((z[:, 3] - z[:, 4 + k]).square().mean().item(), 3) for k in range(8)])
    rng = np.random.default_rng(0)
    for d in (1, 2):
        shifted = np.zeros_like(clips[:, 4:])
        for i in range(a.hold):
            for k in range(8):
                ax, s = int(rng.integers(2)), (d if rng.integers(2) else -d)
                f = np.roll(clips[i, 4 + k], s, axis=ax)
                idx = [slice(None), slice(None)]
                idx[ax] = slice(0, d) if s > 0 else slice(-d, None)
                f[tuple(idx)] = 0  # no wrap-around
                shifted[i, k] = f
        zs = enc(shifted)
        print(f"{d}-px shift t1..t8", [round((zs[:, k] - z[:, 4 + k]).square().mean().item(), 3) for k in range(8)])


if __name__ == "__main__":
    main()
