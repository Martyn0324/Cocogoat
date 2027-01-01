"""postmortem/bench: a run resumed from its resume.pt ends exactly as the uninterrupted run, in the VAE bench and the
pixel-GAN bench (the latent-GAN bench's test is in test_lgan_bench.py). resume.pt is written after step N's
evaluation and before its training step; these benches used to restart at N + 1, one update short, each later step
drawing the previous step's random numbers, so a worker restart changed a run's result. Tiny models on random
images; the ResNet-18 features are pooled pixels and LPIPS has random weights (no downloads)."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", ROOT / "postmortem" / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pooled(x, bs=250):
    return F.adaptive_avg_pool2d(x, 2).flatten(1).double().numpy()


def run(mod, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["bench.py"] + argv)
    threads, np_state = torch.get_num_threads(), np.random.get_state()
    try:
        with torch.random.fork_rng():
            mod.main()
    finally:
        torch.set_num_threads(threads)
        np.random.set_state(np_state)


def uninterrupted_and_resumed(tmp_path, monkeypatch, mod, argv, final):
    """A: 6 steps, evaluations at 0, 3 and 6 (its resume.pt is left at step 3); B: from a copy of that resume.pt, as
    if A had been killed after it. Returns both runs' final files and logs."""
    run(mod, monkeypatch, argv + ["--out", str(tmp_path / "A")])
    assert torch.load(tmp_path / "A" / "resume.pt", weights_only=False)["step"] == 3
    (tmp_path / "B").mkdir()
    shutil.copy(tmp_path / "A" / "resume.pt", tmp_path / "B" / "resume.pt")
    run(mod, monkeypatch, argv + ["--out", str(tmp_path / "B")])
    files = [torch.load(tmp_path / d / final, weights_only=False) for d in ("A", "B")]
    logs = [[json.loads(r) for r in open(tmp_path / d / "log.jsonl")] for d in ("A", "B")]
    return files, logs


def assert_same_run(files, logs):
    fa, fb = files
    assert fa.keys() == fb.keys()
    for k in fa:
        if isinstance(fa[k], dict) and all(isinstance(v, torch.Tensor) for v in fa[k].values()):
            different = [n for n in fa[k] if not torch.equal(fa[k][n], fb[k][n])]
            assert not different, f"{k}: {len(different)} tensors differ, e.g. {different[:3]}"
        else:
            assert fa[k] == fb[k], k
    la, lb = logs
    assert [r["step"] for r in la] == [0, 3, 6]
    assert [r["step"] for r in lb] == [6]  # step 3 was evaluated and logged before the checkpoint
    drop = lambda r: {k: v for k, v in r.items() if k != "elapsed"}  # noqa: E731
    assert drop(la[-1]) == drop(lb[-1])


def images(path, n, res):
    np.save(path, np.random.default_rng(0).integers(0, 256, (n, res, res, 3), dtype=np.uint8))
    return str(path)


def test_vae_bench_resumes_exactly(tmp_path, monkeypatch):
    from cocogoat.losses.perceptual import PerceptualLoss
    V = load("vae_bench")
    monkeypatch.setattr(V, "features", pooled)
    monkeypatch.setattr(V, "PerceptualLoss", lambda device: PerceptualLoss(device, random_weights=True))
    argv = ["--data", images(tmp_path / "x.npy", 4032, 32), "--res", "32", "--n_test", "32", "--channels", "8,8,16",
            "--blocks", "1,1,1", "--latent", "4", "--kernel", "3", "--attn", "0", "--steps", "6", "--eval_every", "3",
            "--batch", "4"]  # the adversarial part starts at step 3 (--adv_start 0.35): the critic's state resumes too
    # (4000 training images: the run ends with fit_latent_stats over training slices up to image 4000, and in
    # torch 2.16 F.pixel_unshuffle returns an empty batch unchanged, which the VAE's encoder cannot take)
    files, logs = uninterrupted_and_resumed(tmp_path, monkeypatch, V, argv, "vae.pt")
    assert_same_run(files, logs)


def test_vae_bench_checkpoint_at_stop_at_is_not_trained_past(tmp_path, monkeypatch):
    """--stop_at N leaves resume.pt at step N (and vae.pt with the weights at the stop: how the latent-GAN bench's
    VAE was made): rerunning the same command must stop at once, not train on."""
    from cocogoat.losses.perceptual import PerceptualLoss
    V = load("vae_bench")
    monkeypatch.setattr(V, "features", pooled)
    monkeypatch.setattr(V, "PerceptualLoss", lambda device: PerceptualLoss(device, random_weights=True))
    argv = ["--data", images(tmp_path / "x.npy", 4032, 32), "--res", "32", "--n_test", "32", "--channels", "8,8,16",
            "--blocks", "1,1,1", "--latent", "4", "--kernel", "3", "--attn", "0", "--steps", "6", "--eval_every", "3",
            "--batch", "4", "--stop_at", "3", "--out", str(tmp_path / "A")]
    run(V, monkeypatch, argv)
    before = [(tmp_path / "A" / f).read_bytes() for f in ("resume.pt", "vae.pt")]
    run(V, monkeypatch, argv)
    assert [(tmp_path / "A" / f).read_bytes() for f in ("resume.pt", "vae.pt")] == before
    assert [json.loads(r)["step"] for r in open(tmp_path / "A" / "log.jsonl")] == [0, 3]


def test_gan_bench_resumes_exactly(tmp_path, monkeypatch):
    G = load("gan_bench")
    monkeypatch.setattr(G, "features", pooled)
    argv = ["--data", images(tmp_path / "x.npy", 96, 32), "--res", "32", "--n_train", "64", "--n_test", "32",
            "--steps", "6", "--eval_every", "3", "--batch", "4", "--width", "16", "--eval_n", "500"]
    files, logs = uninterrupted_and_resumed(tmp_path, monkeypatch, G, argv, "final.pt")
    assert_same_run(files, logs)
