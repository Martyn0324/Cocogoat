"""postmortem/bench/lgan_bench.py: the decoder's adversarial / anchor ratio, --dec_adv. One value is the constant the
bench always used (F1's 0.1, F3's 0: bit for bit the same float); two values are the user's schedule (the anchor
alone at first, the adversarial part rising as the generator trains), a cosine from the first value to the second."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_bench():
    spec = importlib.util.spec_from_file_location("lgan_bench", ROOT / "postmortem" / "bench" / "lgan_bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = load_bench()
REQUIRED = ["--vae", "v.pt", "--out", "o"]


def test_one_value_is_the_old_constant_at_every_step():
    for v in (0.1, 0.0):
        args = B.build_parser().parse_args(REQUIRED + ["--dec_adv", str(v)])
        assert args.dec_adv == [v]
        for progress in (0.0, 0.25, 0.5, 1.0):
            assert B.dec_adv_at(args.dec_adv, progress) == v  # exactly the float the old --dec_adv gave
    assert B.build_parser().parse_args(REQUIRED).dec_adv == [0.1]  # the default is unchanged


def test_two_values_ramp_from_the_anchor_alone_to_the_end_value():
    args = B.build_parser().parse_args(REQUIRED + ["--dec_adv", "0", "0.2"])
    assert args.dec_adv == [0.0, 0.2]
    steps = 4000
    ws = [B.dec_adv_at(args.dec_adv, s / steps) for s in range(steps + 1)]
    assert ws[0] == 0.0  # step 0: the anchor alone, as F3
    assert ws[-1] == pytest.approx(0.2)
    assert all(b >= a for a, b in zip(ws, ws[1:]))  # never falls
    assert ws[steps // 2] == pytest.approx(0.1)
    assert sum(ws) / len(ws) == pytest.approx(0.1, abs=1e-6)  # the same average as F1's constant 0.1
    assert ws[steps // 3] == pytest.approx(0.05, abs=1e-3)  # a quarter of the end value by a third of the run


def test_more_than_two_values_are_refused():
    with pytest.raises(ValueError):
        B.dec_adv_at([0.0, 0.1, 0.2], 0.5)


def _tiny_bench_run(tmp_path, monkeypatch, out):
    """Six steps of the bench (evaluations at 0, 3 and 6) on random images with a tiny VAE, the decoder fine-tuned
    as in F3/F4; the ResNet-18 features are pooled pixels and LPIPS has random weights (no downloads)."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    from cocogoat.losses.perceptual import PerceptualLoss
    from cocogoat.models.vae import VAE, VAEConfig

    vae_path, data_path = tmp_path / "vae.pt", tmp_path / "data.npy"
    if not vae_path.exists():
        torch.manual_seed(0)
        cfg = VAEConfig(channels=(16, 16, 32, 32), blocks=(1, 1, 1, 1), mid_blocks=1, heads=2, expansion=2.0)
        import dataclasses
        torch.save({"vae_config": dataclasses.asdict(cfg), "vae": VAE(cfg).state_dict()}, vae_path)
        np.save(data_path, np.random.default_rng(0).integers(0, 256, (160, 64, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(B, "features", lambda x, bs=250: F.adaptive_avg_pool2d(x, 2).flatten(1).double().numpy())
    monkeypatch.setattr(B, "PerceptualLoss", lambda device: PerceptualLoss(device, random_weights=True))
    monkeypatch.setattr(sys, "argv", ["lgan_bench.py", "--vae", str(vae_path), "--data", str(data_path), "--out",
                                      str(out), "--steps", "6", "--eval_every", "3", "--eval_n", "500", "--n_test",
                                      "64", "--batch", "4", "--g_width", "16", "--g_depth", "2", "--d_width", "16",
                                      "--img_real", "pixels", "--dec_ft", "1", "--dec_adv", "0", "0.2"])
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng():
            B.main()
    finally:
        torch.set_num_threads(threads)


def test_a_resumed_run_ends_exactly_as_the_uninterrupted_one(tmp_path, monkeypatch):
    """resume.pt is written after step N's evaluation and before its training step. A resumed run must redo that
    step from the saved random state and not log step N again; it used to restart at N + 1, one update short, each
    later step drawing the previous step's random numbers, so a restart changed the run's result."""
    import json
    import shutil

    import torch

    _tiny_bench_run(tmp_path, monkeypatch, tmp_path / "A")
    assert torch.load(tmp_path / "A" / "resume.pt", weights_only=False)["step"] == 3  # left by the step-3 evaluation
    (tmp_path / "B").mkdir()
    shutil.copy(tmp_path / "A" / "resume.pt", tmp_path / "B" / "resume.pt")  # as if A had been killed after it
    _tiny_bench_run(tmp_path, monkeypatch, tmp_path / "B")
    fa, fb = (torch.load(tmp_path / d / "final.pt", weights_only=False) for d in ("A", "B"))
    assert fa.keys() == fb.keys() == {"G", "G_ema", "decoder"}
    for k in fa:
        assert fa[k].keys() == fb[k].keys()
        different = [n for n in fa[k] if not torch.equal(fa[k][n], fb[k][n])]
        assert not different, f"{k}: {len(different)} tensors differ, e.g. {different[:3]}"
    la, lb = ([json.loads(r) for r in open(tmp_path / d / "log.jsonl")] for d in ("A", "B"))
    assert [r["step"] for r in la] == [0, 3, 6]
    assert [r["step"] for r in lb] == [6]  # step 3 was evaluated and logged before the checkpoint
    drop = lambda r: {k: v for k, v in r.items() if k != "elapsed"}  # noqa: E731
    assert drop(la[-1]) == drop(lb[-1])
