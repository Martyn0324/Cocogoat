"""Does a larger dataset make a direction's distribution Gaussian? (CPU, seconds; MNIST training digits.)

Excess kurtosis (0 for a Gaussian, -2 its minimum) of the digits along chosen directions (pixels, local averages,
local differences, large averages) and along random unit directions, for 600, 6k and 60k images. Then the central
limit theorem itself: the mean of the centre pixel over m random images, m = 1..1000 (20k batches).
Usage (repo root): PYTHONPATH=. python postmortem/bench/score_gaussianity_check.py MNIST_DIR
MNIST_DIR holds torchvision's MNIST/ (downloaded if missing). Results: evidence.md.
"""
import sys

import numpy as np

from cocogoat.data.video import load_mnist_digits


def kurt(v: np.ndarray) -> float:
    v = v - v.mean()
    return float((v ** 4).mean() / (v ** 2).mean() ** 2 - 3.0)


def directions(img: np.ndarray) -> dict:
    c = img[:, 12:16, 12:16]  # the 4x4 block at the centre
    return {"centre pixel": img[:, 14, 14],
            "2x2 average": img[:, 13:15, 13:15].mean((1, 2)),
            "2x2 left-right difference": (img[:, 13:15, 13] - img[:, 13:15, 14]).mean(1),
            "4x4 top-bottom difference": c[:, :2].mean((1, 2)) - c[:, 2:].mean((1, 2)),
            "14x14 average (a quadrant)": img[:, :14, :14].mean((1, 2)),
            "28x28 average (whole image)": img.mean((1, 2))}


def main():
    x = load_mnist_digits(sys.argv[1], True).astype(np.float64) / 255.0  # (60000, 28, 28) in [0, 1]
    rng = np.random.default_rng(0)
    W = rng.standard_normal((784, 200))
    W /= np.linalg.norm(W, axis=0)
    sizes = (600, 6000, 60000)
    print(f"{'direction':34s}" + "".join(f"{n:>10d}" for n in sizes))
    rows = {}
    for n in sizes:
        sub = x[rng.permutation(len(x))[:n]]
        for k, v in directions(sub).items():
            rows.setdefault(k, []).append(kurt(v))
        proj = sub.reshape(n, -1) @ W
        rows.setdefault("random direction (median of 200)", []).append(float(np.median([kurt(p) for p in proj.T])))
    for k, v in rows.items():
        print(f"{k:34s}" + "".join(f"{a:10.2f}" for a in v))
    print("\nthe mean of the centre pixel over m random images (20k batches)")
    c = x[:, 14, 14]
    for m in (1, 10, 100, 1000):
        means = c[rng.integers(0, len(c), (20000, m))].mean(1)
        print(f"m = {m:5d}: excess kurtosis {kurt(means):7.2f}")


if __name__ == "__main__":
    main()
