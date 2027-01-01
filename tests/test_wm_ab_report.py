"""postmortem/bench/wm_ab_report.py applies readings fixed before the GPU runs (its docstring): these tests check
that each verdict follows its rule on synthetic logs whose right answer is known, and that the report and its
plain-words summary are written for a partial set of runs (what a notebook's "Run all" meets when a run stops)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_report():
    spec = importlib.util.spec_from_file_location("wm_ab_report", ROOT / "postmortem" / "bench" / "wm_ab_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = load_report()


def row(step: int, single: float, es: float, ink4: float, fade: float, mean: float | None = None,
        spread: float = 0.1, train_ratio: float = 1.0, H: int = 8) -> dict:
    """One evaluation row as postmortem/bench/t5_mse_only.py logs it (8 horizons; the same value at each)."""
    mean = single if mean is None else mean
    return {"step": step, "hold_wm": [single] * H, "ens_mean_wm": [mean] * H, "ens_spread": [spread] * H,
            "ens_es": [es] * H, "fade": {"t1": fade, "t4": fade, "t8": fade},
            "hold_scale_energy": [[1.0, 1.0, 1.0, 1.0]] * H, "ink_f1": {"t1": ink4, "t4": ink4, "t8": ink4},
            "hold_copy": [1.0] * H, "copy_ink_f1": {"t1": 0.6, "t4": 0.2, "t8": 0.1},
            "train_wm": [single * train_ratio] * H}


def m(**kw) -> dict:
    return R.metrics(row(6000, **kw), 4)


def test_reference_verdicts_follow_C1_C2_C3():
    ref = m(single=0.5, es=0.6, ink4=0.30, fade=0.2)
    # C1 (lower energy score everywhere), C2 favours the run (+0.05 or more), C3 (corrected mean <= 1.15x): better
    assert R.compare(m(single=1.0, es=0.5, ink4=0.36, fade=1.0, mean=0.5), ref)[1] == "the run is better"
    # C2 favours the reference: the reference is better, whatever C1 says
    assert R.compare(m(single=1.0, es=0.5, ink4=0.24, fade=1.0, mean=0.5), ref)[1] == "the reference is better"
    # C3 fails (corrected mean 0.7 - 0.1 / 4 = 0.675 > 1.15 x 0.5 = 0.575): the reference is better
    assert R.compare(m(single=1.0, es=0.5, ink4=0.36, fade=1.0, mean=0.7), ref)[1] == "the reference is better"
    # stroke F1 within 0.05 (a tie) with C1 and C3 holding: no clear winner
    assert R.compare(m(single=1.0, es=0.5, ink4=0.33, fade=1.0, mean=0.5), ref)[1] == "no clear winner"
    # C1 fails (energy score higher), C2 favours the run, C3 holds: no clear winner
    assert R.compare(m(single=1.0, es=0.7, ink4=0.40, fade=1.0, mean=0.5), ref)[1] == "no clear winner"


def test_pair_verdicts_follow_E1_E2_and_the_C4_tie_break():
    a = m(single=1.0, es=0.50, ink4=0.40, fade=1.0)
    b = m(single=1.0, es=0.50, ink4=0.30, fade=1.0)
    assert R.compare_pair(a, b)[1].startswith("the first")        # E1 favours a, its energy score not worse
    assert R.compare_pair(b, a)[1].startswith("the second")
    worse = m(single=1.0, es=0.53, ink4=0.40, fade=1.0)            # 0.53 > 1.05 x 0.50: E2 fails for it
    assert R.compare_pair(worse, b)[1] == "no clear winner"
    tie_bright = m(single=1.0, es=0.50, ink4=0.32, fade=0.9)
    tie_faded = m(single=1.0, es=0.50, ink4=0.30, fade=0.6)
    assert R.compare_pair(tie_bright, tie_faded)[1].startswith("the first")   # tie on E1: the one holding C4
    assert R.compare_pair(tie_faded, tie_bright)[1].startswith("the second")
    assert R.compare_pair(tie_bright, tie_bright)[1] == "no clear winner"


def test_winner_names_the_run_a_verdict_picks():
    assert R.winner("the run is better", "HA", "TW") == "HA"
    assert R.winner("the reference is better", "HA", "TW") == "TW"
    assert R.winner(R.compare_pair(m(single=1.0, es=0.5, ink4=0.4, fade=1.0),
                                   m(single=1.0, es=0.5, ink4=0.3, fade=1.0))[1], "HA", "ES") == "HA"
    assert R.winner("no clear winner", "HA", "TW") is None


def test_report_and_summary_are_written_for_a_partial_set_of_runs(tmp_path, monkeypatch):
    """TW and HA finished, ES stopped at step 3000 of 6000, MS and the 30,000-step runs never started."""
    logs = {"TW_6000": [row(s, single=0.5, es=0.6, ink4=0.30, fade=0.2) for s in (500, 6000)],
            "HA_6000": [row(s, single=1.0, es=0.5, ink4=0.36, fade=1.0, mean=0.5) for s in (500, 6000)],
            "ES_6000": [row(s, single=1.0, es=0.5, ink4=0.31, fade=0.5, mean=0.5) for s in (500, 3000)]}
    for n, rows in logs.items():
        (tmp_path / f"{n}.json").write_text(json.dumps(rows))
    runs = ["TW_6000", "ES_6000", "HA_6000", "MS_6000", "TW_30000"]
    monkeypatch.setattr(sys, "argv", ["wm_ab_report.py", "--dir", str(tmp_path), "--runs", *runs, "--note", "t"])
    R.main()
    s = (tmp_path / "summary.txt").read_text()
    assert "Not run yet: MS_6000, TW_30000" in s
    assert "HA_6000 vs TW_6000: HA_6000 is better." in s
    assert "ES_6000 vs TW_6000" not in s and "ES_6000 vs HA_6000" not in s   # no verdict for a run still going
    assert "(not finished: step 3000)" in s
    assert "Fades (brightness below 0.7 of the real frames at t1 / t4 / t8): TW_6000 yes; HA_6000 no." in s
    assert max(len(x) for x in s.splitlines()) <= 120
    md = (tmp_path / "report.md").read_text()
    assert md.index("## Summary (plain words)") < md.index("## Schedule: 6000 steps")
