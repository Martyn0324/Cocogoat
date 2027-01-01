"""Control for the Task 5 rehearsal (bench/t5_rehearsal.py): its world model trained on the MSE terms alone.

Same world model, latents (the rehearsal's VAE), batches, conditioning, context noise, optimiser (Adam with
beta1 = 0, the stage's lr and beta2 schedules at the rehearsal's pace) and gradient clipping as the world-GAN
stage, with no critic: loss = rollout MSE + context MSE. Every 100 steps it prints the held-out latent MSE per
rollout step (the first ctx + roll frames of each held-out clip) next to copying the last context frame. Used for
Task 5 root cause 10 (postmortem.md): can this world model leave "copy the last frame" without the critics?
Options for the fading investigation (E4 in CHECKPOINT.md): --beta1 (Task 5 uses Adam with beta1 = 0),
--horizon (held-out rollout length, sliding window past the trained positions as in Task 5's evaluation) and
--grid_every (rollout grids, 3 rows per clip: real frames, decoded real frames, decoded context + decoded
prediction; the rehearsal VAE's reconstructions are dim, so compare rows 2 and 3, not 1 and 3). Each
evaluation also logs "fade": the mean brightness of the decoded
predicted frames over that of the decoded real frames at horizons 1, 4 and the last (1.0 = no fading, 0 = black).
E5 options: --loss energy (energy score over two rollouts per context instead of the MSE terms: a proper scoring
rule, minimised by the true distribution of futures rather than by their mean), --ens K (every 500 steps, K
samples per held-out clip: ensemble-mean MSE, spread and energy score; "hold_energy" is E[pred^2] / E[real^2] per
horizon for the single sample), --train_eval N (the same metrics on N
training clips, for memorisation) and --save. These evaluations restore the random state, so they leave the
training run unchanged.
E5b options: --loss mscrps (cocogoat.losses.multiscale_crps over two rollouts: per-element CRPS of the latent
frames average-pooled at scales 1, 2, 4 and 8, which sees spatial dependence that the whole-frame energy score
loses in 1024 dimensions; postmortem/evidence.md), --noise_share frame (one noise vector per frame, shared by
all tokens, instead of the model's per-token draws: FGN-like low-dimensional noise, added at the input because
the world model has no noise-conditioned norm), and "hold_scale_energy" (no random draw): per horizon, the
energy of the single-sample prediction average-pooled at scales 1, 2, 4, 8 over that of the real frames
(unstructured noise keeps ~1 at scale 1 and drops at coarse scales). --init_ckpt also takes a --save file.
E5c options: --loss haar (cocogoat.losses.haar_crps: multiscale_crps's cell averages plus, at each scale, the
three differences between half-size sub-cells, which see edges and orientation) and --samples M (rollouts per
context for the distributional losses; default 2).
--device cuda runs it on a GPU (notebooks/06_world_model_loss_ab.ipynb); the default, cpu, is the CPU runs' path.
E6 option: --lr_mult F (both ends of the stage's lr schedule times F; default 1 = unchanged: is the run lr-limited?).
Stroke overlap (logged from 2027-01-01 ~07:45 UTC; no random draw, so the training stream is unchanged): at t1, t4 and
the last horizon, the decoded prediction's ink (pixels whose brightest channel exceeds 0.25: every digit has one
channel at full intensity) against the decoded real frame's, with 1 px of tolerance: precision = predicted ink within
1 px of real ink, recall = real ink within 1 px of predicted ink, ink_f1 their harmonic mean (0 without predicted
ink); ink_ratio = predicted / real ink pixels; copy_ink_f1 the same for the last context frame (copy baseline).
--ckpt_every N saves a resume checkpoint (model, optimiser, random state, logged rows) next to --out every N steps;
a run whose checkpoint exists continues from it, exactly as if uninterrupted (its other options must match).
--stop_at S stops after the checkpoint at step S.

Usage (repo root): PYTHONPATH=. python postmortem/bench/t5_mse_only.py --run DIR --mnist DIR --out FILE.json"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_rehearsal as R  # noqa: E402
import cocogoat.tasks.task5_world_gan as t5  # noqa: E402
from cocogoat.data.video import ClipBank, LatentClipBank  # noqa: E402
from cocogoat.losses import energy_score, haar_crps, multiscale_crps  # noqa: E402
from cocogoat.metrics.video import ink_mask, stroke_f1  # noqa: E402
from cocogoat.models.vae import load_vae  # noqa: E402
from cocogoat.models.world import WorldModel  # noqa: E402
from cocogoat.tasks.task4_hires import perturb  # noqa: E402
from cocogoat.train.adversarial import make_adam  # noqa: E402
from cocogoat.train.utils import cosine_interp, save_grid, set_optimizer_hparams  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the rehearsal's --out (reads vae/vae.pt)")
    ap.add_argument("--mnist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--pace", type=float, default=0.47 / (2.5 * 698),
                    help="schedule progress per step (the rehearsal's control arm: 698 steps in 0.47 of 2.5 h)")
    ap.add_argument("--train_clips", type=int, default=360)
    ap.add_argument("--hold", type=int, default=40)
    ap.add_argument("--emb_ref_train", type=int, default=0,
                    help="E6 D4: centre the clip embeddings as a run with this many training clips does (0: on "
                         "all clips), so that more training clips leave the held-out clips' conditioning as it was")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--beta1", type=float, default=0.0, help="Adam beta1 (Task 5's world-GAN stage uses 0)")
    ap.add_argument("--horizon", type=int, default=0, help="held-out rollout steps (0 = the training roll)")
    ap.add_argument("--grid_every", type=int, default=0, help="save a rollout grid every N steps (0 = never)")
    ap.add_argument("--init_ckpt", default=None,
                    help="start from a world-GAN stage checkpoint's world model (with --steps 0: evaluate it only)")
    ap.add_argument("--init_key", default="E_wm", help="E_wm (the EMA the stage evaluates) or G_wm")
    ap.add_argument("--train_eval", type=int, default=0,
                    help="also evaluate on the first frames of this many TRAINING clips (train_* keys: the gap "
                         "to the held-out clips shows memorisation)")
    ap.add_argument("--save", default=None, help="save the final world model's state_dict here")
    ap.add_argument("--loss", choices=("mse", "energy", "mscrps", "haar"), default="mse",
                    help="energy: energy score over --samples rollouts per context (same inputs, different model "
                         "noise); mscrps: multi-scale CRPS over the same rollouts; haar: Haar CRPS over them")
    ap.add_argument("--samples", type=int, default=2, help="rollouts per context for energy, mscrps and haar")
    ap.add_argument("--noise_share", choices=("token", "frame"), default="token",
                    help="frame: one noise vector per frame shared by all tokens (token: the model's own draws)")
    ap.add_argument("--ens", type=int, default=0,
                    help="every 500 steps, also roll out this many samples per held-out clip (ens_* keys: "
                         "ensemble-mean MSE, spread, energy score)")
    ap.add_argument("--ckpt_every", type=int, default=0,
                    help="save a resume checkpoint (<out>.resume.pt) every N steps and continue from it if it exists")
    ap.add_argument("--device", default="cpu", help="cpu (the CPU benches) or cuda")
    ap.add_argument("--lr_mult", type=float, default=1.0, help="E6: both ends of the lr schedule times this factor")
    ap.add_argument("--stop_at", type=int, default=0,
                    help="stop after the checkpoint at this step (needs --ckpt_every)")
    a = ap.parse_args()
    if a.stop_at and (not a.ckpt_every or a.stop_at % a.ckpt_every):
        ap.error("--stop_at must be a multiple of --ckpt_every")
    if not 0 <= a.emb_ref_train <= a.train_clips:
        ap.error("--emb_ref_train must be between 0 and --train_clips")
    if a.samples < 2:
        ap.error("--samples must be >= 2")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    args = argparse.Namespace(out=a.run, frames=a.frames, hold=a.hold, gan_hours=2.5, batch=16, vae_hours=0.5)
    cfg = R.rehearsal_config(args)
    if a.lr_mult != 1.0:
        cfg.lr = tuple(x * a.lr_mult for x in cfg.lr)
        print(f"--lr_mult {a.lr_mult:g}: lr schedule {cfg.lr[0]:.3g} -> {cfg.lr[1]:.3g}", flush=True)
    low, seg, _, _, emb, _ = R.make_data(a.mnist, a.train_clips, a.hold, a.frames, a.emb_ref_train)
    dev = torch.device(a.device)
    vae = load_vae(Path(a.run) / "vae" / "vae.pt", dev).requires_grad_(False).eval()
    lc, ls = vae.cfg.latent_channels, cfg.low_res // vae.cfg.downsample
    train = seg < a.train_clips
    bank = (LatentClipBank(t5._Rows(low, np.flatnonzero(train)), seg[train], vae.encode_normalized, dev)
            if a.steps else None)  # an evaluation-only run (--steps 0) needs no training latents
    T = cfg.ctx + cfg.roll
    H = a.horizon or cfg.roll
    cfg.wm.latent_channels, cfg.wm.latent_size, cfg.wm.max_frames = lc, ls, T - 1
    G_wm = WorldModel(cfg.wm).to(dev)
    if a.init_ckpt:
        ck = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        G_wm.load_state_dict(ck[a.init_key] if a.init_key in ck else ck)  # a stage checkpoint or a --save file
    emb_t = torch.from_numpy(emb).to(dev)
    held = range(a.train_clips, a.train_clips + a.hold)
    L = cfg.ctx + max(H, cfg.roll)
    hold_idx = np.concatenate([np.flatnonzero(seg == s)[:L] for s in held])
    with torch.no_grad():
        x = ClipBank.to_float(torch.from_numpy(low[hold_idx]).to(dev).permute(0, 3, 1, 2))
        zh = vae.encode_normalized(x).float().view(a.hold, L, lc, ls, ls)
        xh = x.view(a.hold, L, *x.shape[1:])
    ch = F.normalize(emb_t[torch.tensor(list(held), device=dev)], dim=-1)
    copy = [(zh[:, cfg.ctx - 1] - zh[:, cfg.ctx + k]).square().mean().item() for k in range(H)]
    fade_k = sorted({0, min(3, H - 1), H - 1})
    scales = [k for k in (1, 2, 4, 8) if ls % k == 0]

    def nz(b, t):  # None: the model draws per-token noise itself (the default; its random stream is unchanged)
        if a.noise_share == "token" or not G_wm.cfg.noise_dim:
            return None
        return torch.randn(b, t, 1, G_wm.cfg.noise_dim, device=dev).expand(-1, -1, G_wm.n_tokens, -1)

    def scale_energy(p, r):  # energy of the prediction over the real frames', after k x k average pooling
        out = []
        for k in scales:
            pp, rr = (F.avg_pool2d(p, k), F.avg_pool2d(r, k)) if k > 1 else (p, r)
            out.append(round((pp.square().mean() / rr.square().mean()).item(), 4))
        return out

    def bright(z):  # mean brightness in [0, 1] of the decoded frames
        return float(((vae.decode_normalized(z).float().clamp(-1, 1) + 1) / 2).mean())

    def ink(z):  # stroke mask of the decoded frames (cocogoat.metrics.video.ink_mask)
        return ink_mask(vae.decode_normalized(z))

    def ink_f1(z, real):  # (F1, predicted / real ink pixels) against a real stroke mask, with 1 px of tolerance
        return stroke_f1(ink(z), real, 1)

    with torch.no_grad():
        real_bright = {k: bright(zh[:, cfg.ctx + k]) for k in fade_k}
        real_ink = {k: ink(zh[:, cfg.ctx + k]) for k in fade_k}
        copy_ink = {f"t{k + 1}": round(ink_f1(zh[:, cfg.ctx - 1], real_ink[k])[0], 4) for k in fade_k}
    copy_ctx = (zh[:, :cfg.ctx - 1] - zh[:, 1:cfg.ctx]).square().mean().item()
    if a.train_eval:  # the same frames of training clips (no random draw)
        tr_idx = np.concatenate([np.flatnonzero(seg == s)[:L] for s in range(a.train_eval)])
        with torch.no_grad():
            xt = ClipBank.to_float(torch.from_numpy(low[tr_idx]).to(dev).permute(0, 3, 1, 2))
            zt = torch.cat([vae.encode_normalized(xt[i:i + 480]).float() for i in range(0, len(xt), 480)])
            zt = zt.view(a.train_eval, L, lc, ls, ls)
            tr_bright = {k: bright(zt[:, cfg.ctx + k]) for k in fade_k}
        ct = F.normalize(emb_t[torch.arange(a.train_eval, device=dev)], dim=-1)
        tr_copy = [(zt[:, cfg.ctx - 1] - zt[:, cfg.ctx + k]).square().mean().item() for k in range(H)]
    opt = make_adam(G_wm.parameters(), cfg.lr[0], cfg.beta2[0], beta1=a.beta1)
    rows, t0, start = [], time.time(), 0
    ck_path = Path(a.out).with_suffix(".resume.pt")
    same = {k: v for k, v in vars(a).items()  # the options a resume must match (all but output paths and stops)
            if k not in ("ckpt_every", "stop_at", "out", "save")}
    if a.ckpt_every and ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        saved = {k: ck["opts"].get(k, ap.get_default(k)) for k in same}  # an option added later: its default
        diff = {k: (saved[k], v) for k, v in same.items() if saved[k] != v}
        if diff:
            raise SystemExit(f"{ck_path} was saved with other options (saved, now): {diff}")
        G_wm.load_state_dict(ck["G_wm"])
        opt.load_state_dict(ck["opt"])
        rows, start, t0 = ck["rows"], ck["step"], time.time() - ck["sec"]
        torch.set_rng_state(ck["rng"])  # after every setup draw: the stream continues where the saved run was
        if dev.type == "cuda" and "cuda_rng" in ck:
            torch.cuda.set_rng_state(ck["cuda_rng"], dev)
        print(f"resumed at step {start}", flush=True)
    for step in range(start, a.steps + 1):
        if step % 100 == 0 and not (start and step == start):  # a resumed step was evaluated before its checkpoint
            G_wm.eval()
            with torch.no_grad():
                preds, ctxp = G_wm.rollout_cached(zh[:, :cfg.ctx], cfg.roll, ch, return_context=True,
                                                  noise=nz(a.hold, T - 1))
                if H != cfg.roll:  # past the trained positions: the sliding window of Task 5's evaluation
                    preds = t5.slide_rollout(G_wm, zh[:, :cfg.ctx], H, ch, noise=nz(a.hold, cfg.ctx + H - 1))
                fade = {f"t{k + 1}": round(bright(preds[:, k]) / real_bright[k], 4) for k in fade_k}
                inks = {f"t{k + 1}": ink_f1(preds[:, k], real_ink[k]) for k in fade_k}
                if a.grid_every and step % a.grid_every == 0:
                    nr = min(4, a.hold)
                    pd = vae.decode_normalized(preds[:nr].flatten(0, 1)).float().clamp(-1, 1)
                    pd = pd.view(nr, H, *pd.shape[1:])
                    rd_ = vae.decode_normalized(zh[:nr, :cfg.ctx + H].flatten(0, 1)).float().clamp(-1, 1)
                    rd_ = rd_.view(nr, cfg.ctx + H, *rd_.shape[1:])
                    rows_g = []
                    for i in range(nr):  # real frames; decoded real frames; decoded context + decoded prediction
                        rows_g += [xh[i, :cfg.ctx + H], rd_[i], torch.cat([rd_[i, :cfg.ctx], pd[i]])]
                    save_grid(torch.cat(rows_g), Path(a.out).parent
                              / f"{Path(a.out).stem}_rollout_{step:05d}.png", nrow=cfg.ctx + H)
                rng = torch.get_rng_state()  # the optional evaluations below leave the training stream as it was
                cuda_rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
                ens_r = {}
                if a.ens > 1 and step % 500 == 0:
                    zk, ck = zh[:, :cfg.ctx].repeat(a.ens, 1, 1, 1, 1), ch.repeat(a.ens, 1)
                    nk = a.ens * a.hold
                    pk = (t5.slide_rollout(G_wm, zk, H, ck, noise=nz(nk, cfg.ctx + H - 1)) if H != cfg.roll
                          else G_wm.rollout_cached(zk, cfg.roll, ck, noise=nz(nk, T - 1))
                          ).float().view(a.ens, a.hold, H, lc, ls, ls)
                    gt = zh[:, cfg.ctx:cfg.ctx + H]
                    ens_r = {"ens_mean_wm": [(pk.mean(0)[:, k] - gt[:, k]).square().mean().item() for k in range(H)],
                             "ens_spread": [pk[:, :, k].var(0).mean().item() for k in range(H)],
                             "ens_es": [energy_score(pk[:, :, k], gt[:, k], 3).item() for k in range(H)]}
                if a.train_eval:
                    pt = (t5.slide_rollout(G_wm, zt[:, :cfg.ctx], H, ct, noise=nz(a.train_eval, cfg.ctx + H - 1))
                          if H != cfg.roll else G_wm.rollout_cached(zt[:, :cfg.ctx], cfg.roll, ct,
                                                                    noise=nz(a.train_eval, T - 1)))
                    train_r = {"train_wm": [(pt[:, k].float() - zt[:, cfg.ctx + k]).square().mean().item()
                                            for k in range(H)], "train_copy": tr_copy,
                               "train_fade": {f"t{k + 1}": round(bright(pt[:, k]) / tr_bright[k], 4) for k in fade_k}}
                torch.set_rng_state(rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, dev)
            G_wm.train()
            r = {"step": step,
                 "hold_wm": [(preds[:, k].float() - zh[:, cfg.ctx + k]).square().mean().item()
                             for k in range(H)],
                 "hold_energy": [(preds[:, k].float().square().mean() / zh[:, cfg.ctx + k].square().mean()).item()
                                 for k in range(H)],
                 "hold_scale_energy": [scale_energy(preds[:, k].float(), zh[:, cfg.ctx + k]) for k in range(H)],
                 "hold_copy": copy, "hold_ctx": (ctxp.float() - zh[:, 1:cfg.ctx]).square().mean().item(),
                 "hold_copy_ctx": copy_ctx, "fade": fade, "ink_f1": {k: round(v[0], 4) for k, v in inks.items()},
                 "ink_ratio": {k: round(v[1], 4) for k, v in inks.items()}, "copy_ink_f1": copy_ink,
                 "sec": time.time() - t0}
            if a.train_eval:
                r.update(train_r)
            r.update(ens_r)
            rows.append(r)
            print(json.dumps(r), flush=True)
            Path(a.out).write_text(json.dumps(rows))
        if step == a.steps:
            if a.save:
                torch.save(G_wm.state_dict(), a.save)
            break
        if a.ckpt_every and step and step % a.ckpt_every == 0 and step != start:
            extra = {"cuda_rng": torch.cuda.get_rng_state(dev)} if dev.type == "cuda" else {}
            torch.save({"step": step, "G_wm": G_wm.state_dict(), "opt": opt.state_dict(), "rng": torch.get_rng_state(),
                        "rows": rows, "sec": time.time() - t0, "opts": same, **extra}, ck_path.with_suffix(".tmp"))
            os.replace(ck_path.with_suffix(".tmp"), ck_path)  # never a half-written checkpoint
            if a.stop_at and step >= a.stop_at:
                print(f"stopped after the checkpoint at step {step}", flush=True)
                return
        progress = step * a.pace
        set_optimizer_hparams(opt, lr=cosine_interp(*cfg.lr, progress), beta2=cosine_interp(*cfg.beta2, progress))
        z, segs = bank.sample_clips(cfg.batch, T)
        c = perturb(emb_t[segs], cfg.cond_noise)
        ctx_z = z[:, :cfg.ctx] + cfg.ctx_noise * torch.randn_like(z[:, :cfg.ctx])
        if a.loss in ("energy", "mscrps", "haar"):  # M rollouts per context: same (perturbed) inputs, other noise
            b, M = ctx_z.shape[0], a.samples
            p2, c2 = G_wm.rollout_cached(ctx_z.repeat(M, 1, 1, 1, 1), cfg.roll, c.repeat(M, 1), return_context=True,
                                         noise=nz(M * b, T - 1))
            p2, c2 = p2.float().view(M, b, *p2.shape[1:]), c2.float().view(M, b, *c2.shape[1:])
            if a.loss == "energy":
                loss = energy_score(p2, z[:, cfg.ctx:], 3) + energy_score(c2, z[:, 1:cfg.ctx], 3)
            elif a.loss == "mscrps":
                loss = multiscale_crps(p2, z[:, cfg.ctx:], scales) + multiscale_crps(c2, z[:, 1:cfg.ctx], scales)
            else:
                loss = haar_crps(p2, z[:, cfg.ctx:], scales) + haar_crps(c2, z[:, 1:cfg.ctx], scales)
        else:
            preds, ctx_preds = G_wm.rollout_cached(ctx_z, cfg.roll, c, return_context=True,
                                                   noise=nz(ctx_z.shape[0], T - 1))
            mse = (preds.float() - z[:, cfg.ctx:]).square().mean()
            mse_ctx = (ctx_preds.float() - z[:, 1:cfg.ctx]).square().mean()
            loss = mse + mse_ctx
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(G_wm.parameters(), 10.0)
        opt.step()


if __name__ == "__main__":
    main()
