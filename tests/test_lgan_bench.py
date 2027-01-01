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
