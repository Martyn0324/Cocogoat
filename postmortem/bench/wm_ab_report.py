"""Report for the world-model loss A/B run with bench/t5_mse_only.py (notebooks/06_world_model_loss_ab.ipynb).

Each run is <dir>/<name>.json (the bench's --out) with grids <dir>/<name>_rollout_<step>.png. A name ending in
_<steps> (TW_6000) belongs to that schedule; other names are grouped by their last logged step. In each group the
reference is the run whose name starts with --ref (the MSE arm, TW); every other run is compared with it.

Numbers come from each run's final evaluation (40 held-out clips; latent MSE on normalised latents, lower is
better): single-sample MSE; the K-sample mean's MSE corrected for ensemble size (ens_mean_wm - ens_spread / K, an
unbiased estimate of an infinite ensemble's mean error: a calibrated K-member ensemble's raw average scores
(1 + 1/K) x the conditional mean's); spread; energy score; decoded brightness / real (fade); stroke F1 (ink_f1:
decoded digit strokes in place, 1 px of tolerance; cocogoat.metrics.video.stroke_f1); train / held-out MSE at t1.

Comparison readings, fixed 2027-01-01 ~07:55 UTC before any GPU run (postmortem/CHECKPOINT.md), per schedule:
  C1 distribution: the run's energy score is lower than the reference's at every horizon;
  C2 strokes in place: stroke F1 at t4, run minus reference: >= +0.05 favours the run, <= -0.05 the reference;
  C3 mean kept: corrected mean <= 1.15x the reference's ens_mean_wm at t1 and t4 (E5's R2 as amended);
  C4 no fading: brightness / real >= 0.7 at t1, t4 and the last horizon (each run);
  C5 no memorisation: train / held-out MSE at t1 >= 0.8 (each run; below it the run is flagged).
  Verdict: the run is better if C1 holds, C2 favours it and C3 holds; the reference is better if C2 favours the
  reference or C3 fails; otherwise no clear winner.
Two non-reference runs (MS against ES; fixed 2027-01-01 ~09:00 UTC, before any GPU run of MS), per schedule:
  E1 strokes in place: stroke F1 at t4, first minus second: >= +0.05 favours the first, <= -0.05 the second;
  E2 distribution: a run's energy score is "not worse" if <= 1.05x the other's at every horizon.
  Verdict: a run is better if E1 favours it and its energy score is not worse; on an E1 tie, the run that holds
  C4 when the other fails it is better; otherwise no clear winner.
Across schedules (same arm): longer training helps if the longest schedule's single-sample MSE is <= 0.8x the
shortest's at t1 and t4. With --cpu_ref the 6000-step group is also compared with the CPU runs (same VAE file):
a check of the GPU port, not a reading.

Usage: python postmortem/bench/wm_ab_report.py --dir RUN_DIR --runs TW_6000 ES_6000 [--shift F] [--cpu_ref]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

# The CPU runs of E5 and E5b (postmortem/evidence.md "E5", "E5b"), step 6000, horizons t1 / t4 / t8: the same VAE file and data.
CPU_REF = {"TW": {"single": [0.1947, 0.5568, 0.7159], "es": [0.4100, 0.6964, 0.7922], "fade": [0.4145, 0.0640, 0.0322]},
           "ES": {"single": [0.3957, 1.1312, 1.4267], "es": [0.3136, 0.5362, 0.6115], "fade": [0.7076, 0.4755, 0.3532]},
           "MS": {"single": [0.4234, 1.1948, 1.4539], "es": [0.3291, 0.5404, 0.6058], "fade": [1.1779, 0.9562, 0.7184]}}


def fmt(v, n=3):
    return " / ".join("-" if x is None else f"{x:.{n}f}" for x in v)


def schedule_of(name: str, rows: list[dict]) -> int:
    m = re.search(r"_(\d+)$", name)
    return int(m.group(1)) if m else rows[-1]["step"]


def metrics(r: dict, K: int) -> dict:
    H = len(r["hold_wm"])
    hk = [0, min(3, H - 1), H - 1]
    tk = [f"t{k + 1}" for k in hk]
    corr = [m - s / K for m, s in zip(r["ens_mean_wm"], r["ens_spread"])]
    se4 = r["hold_scale_energy"][min(3, H - 1)]
    ink = r.get("ink_f1", {})
    return {"step": r["step"], "H": H, "hk": hk, "single": [r["hold_wm"][k] for k in hk],
            "ens_mean_all": r["ens_mean_wm"], "corr": [corr[k] for k in hk], "corr_all": corr,
            "spread": [r["ens_spread"][k] for k in hk], "es": [r["ens_es"][k] for k in hk], "es_all": r["ens_es"],
            "fade": [r["fade"][t] for t in tk], "d5": max(abs(math.log(x)) for x in se4),
            "copy": [r["hold_copy"][k] for k in hk], "ink": [ink.get(t) for t in tk],
            "ink_ratio": [r.get("ink_ratio", {}).get(t) for t in tk],
            "copy_ink": [r.get("copy_ink_f1", {}).get(t) for t in tk],
            "mem": r["train_wm"][0] / r["hold_wm"][0] if "train_wm" in r else None}


def compare(m: dict, ref: dict) -> tuple[dict, str]:
    k4 = min(3, m["H"] - 1)
    c1 = all(x < y for x, y in zip(m["es_all"], ref["es_all"]))
    d_ink = None if m["ink"][1] is None or ref["ink"][1] is None else m["ink"][1] - ref["ink"][1]
    c2 = "n/a" if d_ink is None else ("run" if d_ink >= 0.05 else "reference" if d_ink <= -0.05 else "tie")
    c3 = all(m["corr_all"][k] <= 1.15 * ref["ens_mean_all"][k] for k in (0, k4))
    res = {"C1 energy score lower at every horizon": c1,
           "C2 stroke F1 at t4 (run - reference)": f"{'n/a' if d_ink is None else f'{d_ink:+.3f}'}: favours {c2}",
           "C3 corrected mean <= 1.15x reference's (t1, t4)": c3}
    if c1 and c2 == "run" and c3:
        verdict = "the run is better"
    elif c2 == "reference" or not c3:
        verdict = "the reference is better"
    else:
        verdict = "no clear winner"
    return res, verdict


def compare_pair(m: dict, o: dict) -> tuple[dict, str]:
    """Readings E1-E2 for two non-reference runs (the docstring above); returns them and the verdict."""
    d_ink = None if m["ink"][1] is None or o["ink"][1] is None else m["ink"][1] - o["ink"][1]
    e1 = "n/a" if d_ink is None else ("first" if d_ink >= 0.05 else "second" if d_ink <= -0.05 else "tie")
    ok_m = all(x <= 1.05 * y for x, y in zip(m["es_all"], o["es_all"]))
    ok_o = all(y <= 1.05 * x for x, y in zip(m["es_all"], o["es_all"]))
    c4_m, c4_o = all(x >= 0.7 for x in m["fade"]), all(x >= 0.7 for x in o["fade"])
    res = {"E1 stroke F1 at t4 (first - second)": f"{'n/a' if d_ink is None else f'{d_ink:+.3f}'}: favours {e1}",
           "E2 first's energy score <= 1.05x second's at every horizon": ok_m,
           "E2 second's energy score <= 1.05x first's at every horizon": ok_o,
           "C4 no fading (first, second)": f"{'yes' if c4_m else 'no'}, {'yes' if c4_o else 'no'}"}
    if e1 == "first" and ok_m:
        verdict = "the first is better"
    elif e1 == "second" and ok_o:
        verdict = "the second is better"
    elif e1 == "tie" and c4_m != c4_o:
        verdict = f"the {'first' if c4_m else 'second'} is better (E1 tie; only it holds C4)"
    else:
        verdict = "no clear winner"
    return res, verdict


def curves(group: dict, path: Path, K: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for name, rows in group.items():
        k4 = min(3, len(rows[-1]["hold_wm"]) - 1)
        st = [r["step"] for r in rows]
        axes[0].plot(st, [r["hold_wm"][k4] for r in rows], label=name)
        er = [r for r in rows if "ens_mean_wm" in r]
        axes[1].plot([r["step"] for r in er], [r["ens_mean_wm"][k4] - r["ens_spread"][k4] / K for r in er],
                     marker=".", label=name)
        axes[2].plot([r["step"] for r in er], [r["ens_es"][k4] for r in er], marker=".", label=name)
        axes[3].plot(st, [r["fade"]["t4"] for r in rows], label=name)
        ir = [r for r in rows if "ink_f1" in r]
        if ir:
            axes[4].plot([r["step"] for r in ir], [r["ink_f1"]["t4"] for r in ir], label=name)
    last = next(iter(group.values()))[-1]
    if "copy_ink_f1" in last:
        axes[4].axhline(last["copy_ink_f1"]["t4"], color="gray", ls="--", label="copy last frame")
    titles = ["single-sample latent MSE, t4", f"{K}-sample mean MSE, corrected for ensemble size, t4",
              "energy score, t4 (lower is better)", "decoded brightness / real, t4 (1 = no fading)",
              "stroke F1, t4 (digits in place; higher is better)"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def grid_tiles(png: Path, clips: int = 4):
    """Per clip (decoded real row, decoded context + prediction row) from a bench grid (3 rows per clip)."""
    from PIL import Image
    img = np.array(Image.open(png).convert("RGB")).astype(np.float32)
    t = img.shape[0] // (3 * clips)
    return [(img[(3 * c + 1) * t:(3 * c + 2) * t], img[(3 * c + 2) * t:(3 * c + 3) * t]) for c in range(clips)], t


def figures(group: dict, d: Path, step: int, tag: str, ctx: int = 4) -> list[str]:
    from PIL import Image, ImageDraw
    names = [n for n in group if (d / f"{n}_rollout_{step:05d}.png").exists()]
    if not names:
        return []
    tiles = {n: grid_tiles(d / f"{n}_rollout_{step:05d}.png") for n in names}
    rows0, t = tiles[names[0]]
    ncol = rows0[0][0].shape[1] // t
    white, lab_w, gap, top = (255, 255, 255), 200, 8, 24
    W, Hh = lab_w + ncol * t, top + 4 * (1 + len(names)) * t + 3 * gap
    fig = Image.new("RGB", (W, Hh), (20, 20, 20))
    dr = ImageDraw.Draw(fig)
    for j in range(ncol):
        dr.text((lab_w + j * t + 18, 6), f"ctx{j + 1}" if j < ctx else f"t{j - ctx + 1}",
                fill=(255, 90, 90) if j == ctx + 3 else white)
    y = top
    for c in range(4):
        for i, (lab, arr) in enumerate([("decoded real", rows0[c][0])] + [(n, tiles[n][0][c][1]) for n in names]):
            fig.paste(Image.fromarray(arr.astype(np.uint8)), (lab_w, y))
            dr.text((8, y + t // 2 - 6), (f"clip {c + 1}: " if i == 0 else "") + lab, fill=white)
            y += t
        y += gap
    dr.line([(lab_w + ctx * t, top), (lab_w + ctx * t, Hh)], fill=(255, 0, 0), width=2)
    dr.rectangle([lab_w + (ctx + 3) * t, top, lab_w + (ctx + 4) * t - 1, Hh - 1], outline=(255, 90, 90))
    f1 = f"rollouts_{tag}.png"
    fig.save(d / f1)
    z, sep, left = 4, 6, 70  # t4 zoomed x4: decoded real and each run, raw then x3 brightness
    cols = ["decoded real"] + names
    cols = cols + [c_ + " x3" for c_ in cols]
    fig2 = Image.new("RGB", (left + len(cols) * (t * z + sep), top + 4 * (t * z + sep)), white)
    dr2 = ImageDraw.Draw(fig2)
    for j, lab in enumerate(cols):
        dr2.text((left + j * (t * z + sep) + 8, 6), lab, fill=(0, 0, 0))
    col = ctx + 3
    for c in range(4):
        base = [x[:, col * t:(col + 1) * t] for x in [rows0[c][0]] + [tiles[n][0][c][1] for n in names]]
        yy = top + c * (t * z + sep)
        dr2.text((8, yy + t * z // 2), f"clip {c + 1}", fill=(0, 0, 0))
        for j, x in enumerate(base + [np.clip(b * 3, 0, 255) for b in base]):
            fig2.paste(Image.fromarray(np.kron(x, np.ones((z, z, 1))).astype(np.uint8)), (left + j * (t * z + sep), yy))
    f2 = f"t4_zoom_{tag}.png"
    fig2.save(d / f2)
    return [f1, f2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="log names (<dir>/<name>.json)")
    ap.add_argument("--ref", default="TW", help="name prefix of the reference (MSE) run in each group")
    ap.add_argument("--ens", type=int, default=4, help="the runs' --ens (samples per held-out clip)")
    ap.add_argument("--shift", default=None, help="bench/shift_ref.py --json output")
    ap.add_argument("--cpu_ref", action="store_true", help="compare the 6000-step runs with the CPU runs of E5")
    ap.add_argument("--out", default="report.md")
    a = ap.parse_args()
    d, K = Path(a.dir), a.ens
    logs = {n: json.loads((d / f"{n}.json").read_text()) for n in a.runs if (d / f"{n}.json").exists()}
    groups: dict[int, dict] = {}
    for n, rows in logs.items():
        groups.setdefault(schedule_of(n, rows), {})[n] = rows
    shift = json.loads(Path(a.shift).read_text()) if a.shift and Path(a.shift).exists() else None
    md = ["# World-model loss A/B", ""]
    missing = [n for n in a.runs if n not in logs]
    if missing:
        md += [f"Not found (not run yet?): {', '.join(missing)}", ""]
    finals: dict[str, dict] = {}
    for sched in sorted(groups):
        group = groups[sched]
        md += [f"## Schedule: {sched} steps", ""]
        ms = {}
        for n, rows in group.items():
            ens_rows = [r for r in rows if "ens_mean_wm" in r]
            if not ens_rows:
                md += [f"{n}: no ensemble evaluation logged yet (it runs every 500 steps with --ens 4)", ""]
                continue
            ms[n] = metrics(ens_rows[-1], K)
            if rows[-1]["step"] < sched:
                md += [f"{n}: **still running** (last evaluation at step {rows[-1]['step']} of {sched}); numbers "
                       f"below are from step {ms[n]['step']}", ""]
            else:
                finals[n] = ms[n]
        if not ms:
            continue
        m0 = next(iter(ms.values()))
        hl = " / ".join(f"t{k + 1}" for k in m0["hk"])
        md += [f"Horizons {hl}. 40 held-out clips.", ""]
        md += ["| run | step | single-sample MSE | mean MSE, corrected | spread | energy score | stroke F1 | ink ratio "
               "| brightness / real | D5 | train / held-out t1 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, m in ms.items():
            mem = "-" if m["mem"] is None else f"{m['mem']:.2f}"
            md.append(f"| {n} | {m['step']} | {fmt(m['single'])} | {fmt(m['corr'])} | {fmt(m['spread'])} | "
                      f"{fmt(m['es'])} | {fmt(m['ink'], 2)} | {fmt(m['ink_ratio'], 2)} | {fmt(m['fade'], 2)} | "
                      f"{m['d5']:.2f} | {mem} |")
        md.append(f"| copy last frame | | {fmt(m0['copy'])} | | | | {fmt(m0['copy_ink'], 2)} | | | | |")
        if shift:
            for s in (1, 2):
                ink = fmt([shift.get(f"ink_f1_shift{s}", [None] * 8)[k] for k in m0["hk"]], 2)
                md.append(f"| true frames shifted {s} px | | {fmt([shift[f'shift{s}'][k] for k in m0['hk']])} | | "
                          f"| | {ink} | | | | |")
        md += ["", "D5: largest |ln| of the latent energy ratios at t4 after 1/2/4/8 average pooling (0 = the real "
               "frames' energy at every scale).", ""]
        unfinished = [n for n in ms if n not in finals]
        if unfinished:
            md += [f"Interim numbers for {', '.join(unfinished)}: readings (C1-C5, verdict) are made only from "
                   "finished runs.", ""]
        for n, m in ms.items():
            if n not in finals:
                continue
            flags = []
            if not all(x >= 0.7 for x in m["fade"]):
                flags.append("C4 fails (fades: brightness below 0.7 of real)")
            if m["mem"] is not None and m["mem"] < 0.8:
                flags.append(f"C5 fails (memorising: train / held-out {m['mem']:.2f})")
            md.append(f"- {n}: " + ("; ".join(flags) if flags else "C4 and C5 hold"))
        md.append("")
        refs = [n for n in ms if n.startswith(a.ref) and n in finals]
        if refs:
            ref = ms[refs[0]]
            for n, m in ms.items():
                if n == refs[0] or n not in finals:
                    continue
                res, verdict = compare(m, ref)
                md += [f"**{n} against {refs[0]}: {verdict}.**", "", "| reading | result |", "|---|---|"]
                md += [f"| {k} | {('yes' if v else 'no') if isinstance(v, bool) else v} |" for k, v in res.items()]
                md.append("")
        others = [n for n in ms if n in finals and not n.startswith(a.ref)]
        for i, n1 in enumerate(others):
            for n2 in others[i + 1:]:
                res, verdict = compare_pair(ms[n1], ms[n2])
                md += [f"**{n1} (first) against {n2} (second): {verdict}.**", "", "| reading | result |",
                       "|---|---|"]
                md += [f"| {k} | {('yes' if v else 'no') if isinstance(v, bool) else v} |" for k, v in res.items()]
                md.append("")
        if a.cpu_ref and sched == 6000:
            md += ["Check of the GPU port against the CPU runs (same VAE file; not a reading):", "",
                   "| run | single-sample MSE, GPU | CPU | energy score, GPU | CPU | brightness / real, GPU | CPU |",
                   "|---|---|---|---|---|---|---|"]
            for n, m in ms.items():
                c = CPU_REF.get(n.split("_")[0])
                if c and n in finals:
                    md.append(f"| {n} | {fmt(m['single'])} | {fmt(c['single'])} | {fmt(m['es'])} | {fmt(c['es'])} | "
                              f"{fmt(m['fade'], 2)} | {fmt(c['fade'], 2)} |")
            md.append("")
        tag = f"{sched}"
        curves(group, d / f"curves_{tag}.png", K)
        md += [f"![curves](curves_{tag}.png)", ""]
        last = max(m["step"] for m in ms.values())
        for f in figures({n: group[n] for n in ms if ms[n]["step"] == last}, d, last, tag):
            md += [f"![{f}]({f})", ""]
    arms: dict[str, list] = {}
    for n in finals:
        arms.setdefault(re.sub(r"_\d+$", "", n), []).append(n)
    lines = []
    for arm, ns in arms.items():
        if len(ns) < 2:
            continue
        ns = sorted(ns, key=lambda x: schedule_of(x, logs[x]))
        s, l_ = finals[ns[0]], finals[ns[-1]]
        r = [l_["single"][0] / s["single"][0], l_["single"][1] / s["single"][1]]
        lines.append(f"| {arm} | {ns[0]} -> {ns[-1]} | {fmt(r, 2)} | {'yes' if max(r) <= 0.8 else 'no'} |")
    if lines:
        md += ["## Longer training", "", "| arm | runs | single-sample MSE, long / short (t1 / t4) | helps (<= 0.8 at "
               "both) |", "|---|---|---|---|"] + lines + [""]
    (d / a.out).write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
