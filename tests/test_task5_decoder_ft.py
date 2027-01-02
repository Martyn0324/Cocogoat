"""Task 5's world-GAN stage with a fine-tuned decoder (the user's decision, 2 January 2027; Task 3's recipe,
tests/test_task3_decoder_ft.py): the image critic sees the training frames themselves, and the decoder trains
(encoder frozen) on its adversarial gradient from G_img's frames, rescaled at its last layer to dec_adv x a
reconstruction anchor's, plus the anchor's gradient. Generation, the SR stage's VAE round trip and every export use
that decoder."""

import dataclasses
import json
import math

import numpy as np
import pytest
import torch


def _world_inputs(tmp_path):
    """The smoke configuration, a random smoke-size VAE and six random clips of 12 frames at 64 px (the last clip is
    held out), as in test_task5_world_gan_resume_continues_the_random_stream."""
    import cocogoat.tasks.task5_world_gan as t5
    from cocogoat.models.vae import VAE

    cfg = t5.smoke_config(t5.Task5Config())
    torch.manual_seed(0)
    vae_path = tmp_path / "vae.pt"
    torch.save({"vae": VAE(cfg.vae_stage.vae).state_dict(), "vae_config": dataclasses.asdict(cfg.vae_stage.vae)},
               vae_path)
    rng = np.random.default_rng(0)
    low = rng.integers(0, 256, (6 * 12, 64, 64, 3), dtype=np.uint8)
    seg = np.repeat(np.arange(6), 12)
    emb = rng.normal(size=(6, 768)).astype(np.float32)
    return t5, cfg, vae_path, low, seg, emb


def _u8(x: torch.Tensor) -> np.ndarray:
    """(N, 3, H, W) in [-1, 1] -> (N, H, W, 3) uint8, as the frames are stored."""
    return ((x.detach().float() + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def _with_mirrors(frames: np.ndarray) -> np.ndarray:
    return np.concatenate([frames, np.ascontiguousarray(frames[:, :, ::-1])])


def _rows(run, kind):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return [r for r in rows if r.get("kind") == kind]


def test_task5_decoder_options_are_refused_before_any_stage_runs(tmp_path, monkeypatch):
    import cocogoat.tasks.task5_world_gan as t5

    for ok in ({}, {"dec_adv": (0.0, 0.2)}, {"img_real": "pixels", "dec_ft": True},
               {"img_real": "pixels", "dec_ft": False}, {"img_real": "decoded", "dec_ft": False}):
        t5.check_decoder_options(t5.Task5Config(**ok))

    def no_data(*a, **k):
        raise AssertionError("the data stage ran before the decoder options were checked")

    monkeypatch.setattr(t5, "prepare_data", no_data)
    for bad in ({"img_real": "real"}, {"img_real": "decoded", "dec_ft": True},
                {"img_real": "pixels", "dec_ft": True, "dec_adv": (0.1, 0.2, 0.3)}):
        with pytest.raises(ValueError):
            t5.run(t5.Task5Config(run_dir=str(tmp_path / "run"), device="cpu", **bad))
        with pytest.raises(ValueError):  # the stage itself too (benches and tests call it directly)
            t5.train_worldgan(t5.Task5Config(**bad), tmp_path / "vae.pt", None, None, None, torch.device("cpu"),
                              tmp_path / "wg")
    assert not (tmp_path / "run").exists() and not (tmp_path / "wg").exists()


def test_latent_bank_can_return_the_frames_and_flips_it_drew():
    """return_index=True gives the same draws plus which frames (and mirror images) the latents came from, so the
    world-GAN stage can show the image critic those very frames."""
    from cocogoat.data.video import ClipBank, LatentClipBank

    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (20, 8, 8, 3), dtype=np.uint8)
    seg = np.repeat(np.arange(2), 10)

    def enc(x):  # a toy encoder: (B, 3, 8, 8) -> (B, 3, 4, 4), not mirror-symmetric
        return x[:, :, ::2, ::2] * torch.arange(1.0, 5.0).view(1, 1, 1, 4)

    bank = LatentClipBank(frames, seg, enc, "cpu", dtype=torch.float32)
    z, s = bank.sample_clips(6, 4, generator=torch.Generator().manual_seed(0))
    z2, s2, idx, flip = bank.sample_clips(6, 4, generator=torch.Generator().manual_seed(0), return_index=True)
    assert torch.equal(z, z2) and torch.equal(s, s2)
    assert flip.dtype == torch.bool and flip.any() and not flip.all()
    x = ClipBank.to_float(torch.from_numpy(frames[idx.numpy()]).permute(0, 1, 4, 2, 3))  # (B, T, 3, H, W)
    x = torch.where(flip[:, None, None, None, None], x.flip(4), x)
    assert torch.equal(enc(x.flatten(0, 1)).view_as(z), z)
    assert torch.equal(torch.as_tensor(seg)[idx[:, 0]], s)


@pytest.mark.parametrize("precompute", [True, False])
def test_task5_world_gan_fine_tunes_the_decoder_against_real_frames(tmp_path, monkeypatch, precompute):
    from cocogoat.data.video import ClipBank
    from cocogoat.losses.perceptual import PerceptualLoss
    from cocogoat.metrics.video import psnr
    from cocogoat.models.vae import VAE, load_vae
    from cocogoat.train.adversarial import AdversarialTrainer

    t5, cfg, vae_path, low, seg, emb = _world_inputs(tmp_path)
    cfg.img_real, cfg.dec_ft, cfg.dec_adv, cfg.precompute_latents = "pixels", True, (0.1,), precompute
    seen = {"critics": [], "anchor": [], "sampled": []}
    d_step, g_loss, lp = AdversarialTrainer.d_step, AdversarialTrainer.g_adversarial_loss, PerceptualLoss.forward
    enc = VAE.encode_normalized

    def recording_d(self, real, fake, cond, step):
        seen["critics"].append((real["img"].detach().clone(), real["lat"].detach().clone()))
        return d_step(self, real, fake, cond, step)

    def recording_g(self, real, fake, cond):
        seen["critics"].append((real["img"].detach().clone(), real["lat"].detach().clone()))
        return g_loss(self, real, fake, cond)

    def recording_lpips(self, x, y):
        seen["anchor"].append(y.detach().clone())
        return lp(self, x, y)

    def recording_encode(self, x, sample=False):
        if sample:
            seen["sampled"].append(x.detach().clone())
        return enc(self, x, sample=sample)

    monkeypatch.setattr(VAE, "encode_normalized", recording_encode)
    monkeypatch.setattr(AdversarialTrainer, "d_step", recording_d)
    monkeypatch.setattr(AdversarialTrainer, "g_adversarial_loss", recording_g)
    monkeypatch.setattr(PerceptualLoss, "forward", recording_lpips)
    vae_bytes = vae_path.read_bytes()
    run = tmp_path / "wg"
    out = t5.train_worldgan(cfg, vae_path, low, seg, emb, torch.device("cpu"), run)

    # The image critic's reals, in the critics' and in the generators' batches: training frames themselves (the
    # mirror image where the clip was flipped), each the very frame whose latent the latent critic sees as real.
    train, held = _with_mirrors(low[seg < 5]), _with_mirrors(low[seg == 5])
    vae = load_vae(str(vae_path), "cpu")
    cand = vae.encode_normalized(ClipBank.to_float(torch.from_numpy(train).permute(0, 3, 1, 2)))
    assert len(seen["critics"]) == 2 * cfg.max_steps
    for img, lat in seen["critics"]:
        px = _u8(img)
        nearest = torch.cdist(lat[:len(px)].flatten(1), cand.flatten(1)).argmin(1)
        assert all(np.array_equal(train[k], px[b]) for b, k in enumerate(nearest.tolist()))
    # the anchor's targets: training frames, never the held-out clip's; it reconstructs posterior samples of them
    # (as the VAE trained), not their means
    held_set = {f.tobytes() for f in held}
    assert len(seen["anchor"]) == len(seen["sampled"]) == cfg.max_steps
    assert all(torch.equal(x, y) for x, y in zip(seen["sampled"], seen["anchor"]))
    for y in seen["anchor"]:
        px = _u8(y)
        assert all(any(np.array_equal(f, t) for t in train) and f.tobytes() not in held_set for f in px)

    # The decoder trained; the checkpoint and the export carry it, and the checkpoint its optimizer. vae.pt is as it
    # was.
    assert vae_path.read_bytes() == vae_bytes
    orig = vae.decoder.state_dict()
    ck = torch.load(run / "ckpt" / "latest.pt", weights_only=False)
    exported = torch.load(out, weights_only=False)["decoder"]
    assert ck["decoder"].keys() == orig.keys() and any(not torch.equal(ck["decoder"][k], orig[k]) for k in orig)
    assert all(torch.equal(exported[k], ck["decoder"][k]) for k in orig)
    assert ck["opt_dec"]["state"]
    train_rows, evals = _rows(run, "train"), _rows(run, "eval")
    assert len(train_rows) == cfg.max_steps
    assert all(r["dec_adv"] == 0.1 and r["dec_w"] > 0 and math.isfinite(r["dec_w"]) and math.isfinite(r["dec_rec"])
               for r in train_rows)
    assert json.loads((run / "DONE").read_text())["decoder_fine_tuned"] is True

    # Each evaluation scores the tuned decoder's reconstructions of the held-out clip (rec_*) beside vae.pt's
    # decoder's (rec_*_start, the same in every row); recomputed here from the frames and the two decoders.
    keys = ("rec_fid", "rec_psnr", "rec_fid_start", "rec_psnr_start")
    assert evals and all(math.isfinite(r[k]) for r in evals for k in keys)
    assert len({(r["rec_fid_start"], r["rec_psnr_start"]) for r in evals}) == 1
    x_held = ClipBank.to_float(torch.from_numpy(low[seg == 5]).permute(0, 3, 1, 2))

    def held_psnr(decoder_state):
        m = load_vae(str(vae_path), "cpu")
        if decoder_state is not None:
            m.decoder.load_state_dict(decoder_state)
        with torch.no_grad():
            return float(psnr(m.decode_normalized(m.encode_normalized(x_held)).clamp(-1, 1), x_held).mean())

    assert abs(held_psnr(None) - evals[0]["rec_psnr_start"]) < 1e-3
    assert abs(held_psnr(ck["decoder"]) - evals[-1]["rec_psnr"]) < 1e-3  # the final evaluation follows the checkpoint
    assert evals[-1]["rec_psnr"] != evals[-1]["rec_psnr_start"]


def test_task5_sr_round_trip_and_generation_use_the_fine_tuned_decoder(tmp_path, monkeypatch):
    """The SR stage learns (and is validated) on the VAE round trip through the decoder that generation uses, and
    the generation system and the final evaluation decode with it."""
    import torch.nn.functional as F

    import cocogoat.tasks.task5_world_gan as t5
    from cocogoat.data.inter4k import make_fake_clips
    from cocogoat.models.vae import load_vae

    monkeypatch.setattr(t5, "LOCAL_CACHE", tmp_path / "cache")
    x = torch.rand(2, 3, 128, 128, generator=torch.Generator().manual_seed(0)) * 2 - 1  # hr frames (smoke: 128 px)
    mapped, train_sr = [], t5.train_sr

    def recording_sr(*a, lr_map=None, **k):  # the map is valid while the SR stage runs (run() then frees its VAE)
        out = train_sr(*a, lr_map=lr_map, **k)
        mapped.append(lr_map(x))
        return out

    monkeypatch.setattr(t5, "train_sr", recording_sr)
    make_fake_clips(tmp_path / "clips", n=4, frames=60, size=(160, 96))
    run = tmp_path / "run"
    t5.main(["--smoke", "--local_clips", str(tmp_path / "clips"), "--run_dir", str(run), "--device", "cpu",
             "--override", '{"img_real": "pixels", "dec_ft": true}'])
    world = torch.load(run / "worldgan" / "world_gan.pt", weights_only=False)
    tuned, frozen = (load_vae(str(run / "vae" / "vae.pt"), "cpu") for _ in range(2))
    tuned.decoder.load_state_dict(world["decoder"])
    with torch.no_grad():  # the round trip through each decoder (low_res 64: hr pooled by 2)
        want = [m.decode_normalized(m.encode_normalized(F.avg_pool2d(x, 2))) for m in (tuned, frozen)]
    assert len(mapped) == 1
    got = mapped[0]
    assert torch.allclose(got, want[0], atol=1e-6) and (got - want[1]).abs().max() > (got - want[0]).abs().max()
    system = t5.WorldGANSystem(run / "worldgan" / "world_gan.pt", run / "sr" / "sr.pt", torch.device("cpu"),
                               amp=False)
    assert all(torch.equal(v, world["decoder"][k]) for k, v in system.vae.decoder.state_dict().items())
    assert "fine-tuned decoder" in (run / "eval" / "report.md").read_text()


def test_task5_resumed_world_gan_keeps_the_fine_tuned_decoder_and_its_optimizer(tmp_path):
    """A session resumed at its checkpoint restores the tuned decoder and its optimizer (not vae.pt's decoder and a
    fresh optimizer); a session resumed with dec_ft off still exports the decoder its generators trained with."""
    from cocogoat.models.vae import load_vae

    t5, cfg, vae_path, low, seg, emb = _world_inputs(tmp_path)
    cfg.img_real, cfg.dec_ft, cfg.dec_adv, cfg.max_steps = "pixels", True, (0.0, 0.2), 2
    run, cpu = tmp_path / "wg", torch.device("cpu")
    t5.train_worldgan(cfg, vae_path, low, seg, emb, cpu, run)
    first = torch.load(run / "ckpt" / "latest.pt", weights_only=False)
    assert first["step"] == 2
    orig = load_vae(str(vae_path), "cpu").decoder.state_dict()
    for dec_ft in (True, False):
        (run / "DONE").unlink()  # as after an interruption: the next session resumes at step 2, with nothing to train
        t5.train_worldgan(dataclasses.replace(cfg, dec_ft=dec_ft), vae_path, low, seg, emb, cpu, run)
        dec = torch.load(run / "world_gan.pt", weights_only=False)["decoder"]
        assert all(torch.equal(dec[k], first["decoder"][k]) for k in orig)
        assert any(not torch.equal(dec[k], orig[k]) for k in orig)
        if dec_ft:  # the checkpoint saved again after the session holds the restored optimizer
            resaved = torch.load(run / "ckpt" / "latest.pt", weights_only=False)
            assert resaved["step"] == 2
            st0, st1 = first["opt_dec"]["state"], resaved["opt_dec"]["state"]
            assert st0 and st0.keys() == st1.keys()
            assert all(torch.equal(st0[i]["exp_avg"], st1[i]["exp_avg"]) for i in st0)


def test_task5_evaluations_also_decode_the_generated_latents_with_vae_pts_decoder(tmp_path):
    """With a fine-tuned decoder every world-GAN evaluation also decodes its generated latents (G_img's frames, the
    world model's last predicted frames) with vae.pt's decoder, scored the same way (dec0_*). With the decoder's
    learning rate at 0 the two decoders stay one, so the scores must match exactly: the same latents, as many. With
    fine-tuning they differ (vae.pt's decoder, not the tuned one). Without fine-tuning no dec0_* is computed."""
    t5, cfg, vae_path, low, seg, emb = _world_inputs(tmp_path)
    cfg = dataclasses.replace(cfg, eval_horizon=4)  # 5 rollouts in the held-out clip: a finite frame KID
    H, cpu = cfg.eval_horizon, torch.device("cpu")
    keys = ("image_fid_256", "image_kid_256_x1000", f"wm_frame_kid_t{H}_x1000")
    for name, changes in (("lr0", {"img_real": "pixels", "dec_ft": True, "dec_lr": 0.0}),
                          ("ft", {"img_real": "pixels", "dec_ft": True}),
                          ("off", {"img_real": "decoded", "dec_ft": False})):
        t5.train_worldgan(dataclasses.replace(cfg, **changes), vae_path, low, seg, emb, cpu, tmp_path / name)
        evals = _rows(tmp_path / name, "eval")
        assert len(evals) == cfg.max_steps + 1  # + the final one
        assert all(math.isfinite(r[k]) for r in evals for k in keys)
        if name == "lr0":
            assert all(r[f"dec0_{k}"] == r[k] for r in evals for k in keys)
        elif name == "ft":
            assert all(math.isfinite(r[f"dec0_{k}"]) and r[f"dec0_{k}"] != r[k] for r in evals for k in keys)
        else:
            assert not any(k.startswith("dec0_") for r in evals for k in r)
