"""Task 3: decoder fine-tuning in the latent-GAN stage (postmortem Task 3 root cause 2 (g), E3; the user chose to use
it on 2027-01-02). The recipe of postmortem/bench/lgan_bench.py: the image critic sees the training images as reals
(img_real "pixels"), and the decoder trains (encoder frozen) on its adversarial gradient from the generator's samples,
rescaled at its last layer to dec_adv x a reconstruction anchor's (L1 + LPIPS on posterior samples of training
images), plus the anchor's own gradient. dec_adv is a constant or a cosine ramp over the budget."""

import json
import math
import shutil

import numpy as np
import pytest
import torch


def _args(arr, run):
    return ["--smoke", "--dataset", "array", "--data_path", str(arr), "--labels", "none", "--run_dir", str(run),
            "--device", "cpu"]


@pytest.fixture(scope="module")
def t3_vae(tmp_path_factory):
    """One smoke VAE stage, shared: (images file, the images, the finished vae/ folder)."""
    import cocogoat.tasks.task1_gan64 as t1
    import cocogoat.tasks.task3_latent_gan as t3

    root = tmp_path_factory.mktemp("t3dec")
    arr = root / "images.npy"
    imgs = np.random.default_rng(0).integers(0, 256, (120, 64, 64, 3), dtype=np.uint8)
    np.save(arr, imgs)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(t1, "LOCAL_CACHE", root / "cache")
        t3.main(_args(arr, root / "base") + ["--stage", "vae"])
    return arr, imgs, root / "base" / "vae"


def _gan_run(t3_vae, run, monkeypatch, override, *extra):
    """The GAN stage in `run` (not named *_smoke, so a later session does not delete it), on the shared VAE."""
    import cocogoat.tasks.task1_gan64 as t1
    import cocogoat.tasks.task3_latent_gan as t3

    arr, _, vae_dir = t3_vae
    if not (run / "vae").exists():
        shutil.copytree(vae_dir, run / "vae")
    monkeypatch.setattr(t1, "LOCAL_CACHE", run.parent / "cache")
    t3.main(_args(arr, run) + ["--stage", "gan", "--override", json.dumps(override), *extra])


def _decoder_of(vae_pt):
    sd = torch.load(vae_pt, weights_only=False)["vae"]
    return {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}


def test_decoder_adversarial_ratio_is_a_constant_or_a_cosine_ramp():
    from cocogoat.tasks.task3_latent_gan import dec_adv_at

    assert dec_adv_at((0.1,), 0.0) == dec_adv_at((0.1,), 0.73) == 0.1
    assert dec_adv_at((0.0, 0.2), 0.0) == 0.0  # the anchor alone at the start (the user's schedule, F4)
    assert dec_adv_at((0.0, 0.2), 0.25) == pytest.approx(0.2 * (1 - math.cos(math.pi / 4)) / 2)  # 0.0293
    assert dec_adv_at((0.0, 0.2), 0.5) == pytest.approx(0.1)
    assert dec_adv_at((0.0, 0.2), 1.0) == pytest.approx(0.2)
    for bad in ((), (0.1, 0.2, 0.3), (-0.1,), (0.0, -0.2)):
        with pytest.raises(ValueError):
            dec_adv_at(bad, 0.5)


def test_decoder_options_are_refused_before_any_stage_runs(tmp_path):
    """A bad combination fails at once, not after the VAE stage: dec_ft needs real pixels as the image critic's
    reals (with decoded reals the critic compares the decoder with itself)."""
    import cocogoat.tasks.task3_latent_gan as t3

    for ok in ({}, {"dec_adv": (0.0, 0.2)}, {"img_real": "pixels", "dec_ft": False},
               {"img_real": "decoded", "dec_ft": False}):
        t3.check_decoder_options(t3.Task3Config(**ok))
    for bad in ({"img_real": "real"}, {"img_real": "decoded", "dec_ft": True}, {"dec_adv": (0.1, 0.2, 0.3)}):
        with pytest.raises(ValueError):
            t3.check_decoder_options(t3.Task3Config(**bad))
        with pytest.raises(ValueError):  # run() checks before it loads any data
            t3.run(t3.Task3Config(**bad, run_dir=str(tmp_path / "r"), data_path=str(tmp_path / "missing.npy"),
                                  dataset="array", device="cpu"))


def test_decoder_gradient_balance_scales_the_adversarial_part_to_the_anchor():
    """The adversarial gradient already in .grad is rescaled so that its norm at the last layer is ratio x the
    anchor's there; the anchor's gradient is then added to every parameter. At ratio 0 only the anchor trains."""
    from cocogoat.tasks.task3_latent_gan import balance_decoder_gradients

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 5), torch.nn.Tanh(), torch.nn.Linear(5, 3))
    x, target = torch.randn(8, 4), torch.randn(8, 3)
    params = list(net.parameters())

    def adv_loss():  # stands in for the generator's adversarial loss through the decoder
        return 7.0 * net(x).square().mean()

    def rec_loss():  # the reconstruction anchor
        return (net(x) - target).abs().mean()

    g_adv = torch.autograd.grad(adv_loss(), params)
    g_rec = torch.autograd.grad(rec_loss(), params)
    for ratio in (0.0, 0.3):
        net.zero_grad(set_to_none=True)
        adv_loss().backward()
        scale = balance_decoder_gradients(net, net[2].weight, rec_loss(), ratio)
        assert (scale * g_adv[2]).norm().item() == pytest.approx(ratio * g_rec[2].norm().item(), rel=1e-3)
        for p, ga, gr in zip(params, g_adv, g_rec):
            assert torch.allclose(p.grad, scale * ga + gr, atol=1e-7)
    assert scale > 0


def test_real_images_follow_the_mirrored_latent_bank():
    """The latent bank holds [originals; their mirror images]: index n_orig + i is image i flipped left-right."""
    from cocogoat.tasks.task3_latent_gan import real_images

    bank = torch.arange(3 * 3 * 2 * 4, dtype=torch.uint8).view(3, 3, 2, 4)  # 3 images, no left-right symmetry

    def f(u):
        return u.float() / 127.5 - 1

    want = torch.stack([f(bank[0]), f(bank[1]).flip(2), f(bank[2]), f(bank[0]).flip(2)])
    assert torch.equal(real_images(bank, torch.tensor([0, 4, 2, 3]), n_orig=3), want)


def test_task3_smoke_run_fine_tunes_the_decoder_against_real_pixels(t3_vae, tmp_path, monkeypatch):
    from cocogoat.losses.perceptual import PerceptualLoss
    from cocogoat.train.adversarial import AdversarialTrainer

    _, imgs, _ = t3_vae
    run = tmp_path / "t3_decft"
    reals, targets = [], []  # the image critic's reals (critic and generator steps); the anchor's targets
    d_step, g_loss = AdversarialTrainer.d_step, AdversarialTrainer.g_adversarial_loss
    lp_forward = PerceptualLoss.forward

    def recording_d_step(self, real, fake, c, step):
        reals.append(real["img"].detach().clone())
        return d_step(self, real, fake, c, step)

    def recording_g_loss(self, real, fake, c):
        reals.append(real["img"].detach().clone())
        return g_loss(self, real, fake, c)

    def recording_lpips(self, x, y):  # LPIPS appears only in the anchor: lpips(reconstruction, target)
        targets.append(y.detach().clone())
        return lp_forward(self, x, y)

    monkeypatch.setattr(AdversarialTrainer, "d_step", recording_d_step)
    monkeypatch.setattr(AdversarialTrainer, "g_adversarial_loss", recording_g_loss)
    monkeypatch.setattr(PerceptualLoss, "forward", recording_lpips)
    shutil.copytree(t3_vae[2], run / "vae")
    vae_bytes = (run / "vae" / "vae.pt").read_bytes()
    _gan_run(t3_vae, run, monkeypatch, {"img_real": "pixels", "dec_ft": True, "dec_adv": [0.1], "eval_n": 32,
                                        "final_eval_n": 64})
    assert (run / "gan" / "DONE").exists()
    assert (run / "vae" / "vae.pt").read_bytes() == vae_bytes  # the tuned decoder never overwrites the VAE file

    # the image critic's reals are training images (or their mirror images), not decoded latents
    px = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 127.5 - 1
    pool = torch.cat([px, px.flip(3)])
    assert len(reals) == 12  # 6 steps, critic and generator
    for batch in reals:
        assert all((pool == x).flatten(1).all(1).any() for x in batch)
    # the anchor reconstructs only images outside the VAE holdout (run()'s split: seed-0 permutation, smoke holdout 16)
    kept = np.setdiff1d(np.arange(120), np.random.default_rng(0).permutation(120)[:16])
    train_pool = pool[np.r_[kept, kept + 120]]
    assert len(targets) == 6
    for batch in targets:
        assert all((train_pool == x).flatten(1).all(1).any() for x in batch)

    # the decoder trained, and travels with the generator in the checkpoint and in every export
    orig = _decoder_of(run / "vae" / "vae.pt")
    gan = run / "gan"
    for name in ("ckpt/latest.pt", "ckpt/best_G_ema.pt", "G_ema_best.pt", "G_ema_final.pt"):
        dec = torch.load(gan / name, weights_only=False)["decoder"]
        assert dec.keys() == orig.keys(), name
        assert any(not torch.equal(dec[k], orig[k]) for k in dec), f"{name}: decoder unchanged"
    assert torch.load(gan / "ckpt" / "latest.pt", weights_only=False)["opt_dec"]["state"]
    # the best export carries the best checkpoint's decoder, the final export the last one
    for a, b in (("ckpt/best_G_ema.pt", "G_ema_best.pt"), ("ckpt/latest.pt", "G_ema_final.pt")):
        da, db = (torch.load(gan / f, weights_only=False)["decoder"] for f in (a, b))
        assert all(torch.equal(da[k], db[k]) for k in da), (a, b)

    logs = [json.loads(line) for line in (gan / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in logs if r.get("kind") == "train"]
    assert train and all(r["dec_adv"] == 0.1 and r["dec_w"] > 0 and np.isfinite(r["dec_rec"]) for r in train)
    evals = [r for r in logs if r.get("kind") == "eval"]
    # the tuned decoder's reconstructions of the VAE's held-out images, beside the original decoder's (constant)
    assert evals and all(np.isfinite(r[k]) for r in evals for k in ("rec_fid", "rec_psnr", "rec_fid_start",
                                                                      "rec_psnr_start"))
    assert len({(r["rec_fid_start"], r["rec_psnr_start"]) for r in evals}) == 1
    assert all(r["rec_psnr"] != r["rec_psnr_start"] for r in evals)  # scored with the tuned decoder
    # every evaluation also decodes its generated latents with vae.pt's decoder (dec0_*; the bench's decoder swap)
    assert {r["tag"] for r in evals} == {"periodic", "final", "best"}
    assert all(np.isfinite(r[f"dec0_{k}"]) for r in evals for k in ("fid", "kid_x1000", "precision", "recall"))
    assert all(r["dec0_fid"] != r["fid"] for r in evals)  # vae.pt's decoder, not the tuned one
    assert "dec0_fid" in (gan / "report.md").read_text()


def test_task3_dec0_scores_decode_the_same_latents_with_vae_pts_decoder(t3_vae, tmp_path, monkeypatch):
    """dec0_* score each evaluation's generated latents decoded by vae.pt's decoder. With the decoder's learning rate
    at 0 the tuned decoder stays vae.pt's, so dec0_* must equal the scores of the decoder in use exactly: the same
    latents, as many. Without fine-tuning the two decoders are one, and no dec0_* is computed."""
    keys = ("fid", "kid_x1000", "precision", "recall")
    ov = {"img_real": "pixels", "dec_ft": True, "dec_lr": 0.0, "eval_n": 32, "final_eval_n": 64}
    for run, override, extra in ((tmp_path / "t3_lr0", ov, ()),
                                 (tmp_path / "t3_off", {**ov, "img_real": "decoded", "dec_ft": False},
                                  ("--max_steps", "2"))):
        _gan_run(t3_vae, run, monkeypatch, override, *extra)
        logs = [json.loads(line) for line in (run / "gan" / "metrics.jsonl").read_text().splitlines()]
        evals = [r for r in logs if r.get("kind") == "eval"]
        assert {r["tag"] for r in evals} == {"periodic", "final", "best"}
        if override["dec_ft"]:
            assert all(r[f"dec0_{k}"] == r[k] for r in evals for k in keys)
        else:
            assert not any(k.startswith("dec0_") for r in evals for k in r)


def test_task3_resumed_run_keeps_the_fine_tuned_decoder_and_its_optimizer(t3_vae, tmp_path, monkeypatch):
    """A session resumed at its checkpoint restores the tuned decoder and its optimizer (not vae.pt's decoder and a
    fresh optimizer), and a session resumed with dec_ft off still decodes with the decoder its generator trained
    with (frozen from then on)."""
    run = tmp_path / "t3_resume"
    ov = {"img_real": "pixels", "dec_ft": True, "dec_adv": [0.0, 0.2], "eval_n": 32, "final_eval_n": 64}
    _gan_run(t3_vae, run, monkeypatch, ov, "--max_steps", "3")
    gan = run / "gan"
    first = torch.load(gan / "ckpt" / "latest.pt", weights_only=False)
    assert first["step"] == 3
    orig = _decoder_of(run / "vae" / "vae.pt")
    for second_ov in (ov, {**ov, "dec_ft": False}):
        (gan / "DONE").unlink()  # as after an interruption: the next session resumes at step 3, with nothing to train
        _gan_run(t3_vae, run, monkeypatch, second_ov, "--max_steps", "3")
        dec = torch.load(gan / "G_ema_final.pt", weights_only=False)["decoder"]
        assert all(torch.equal(dec[k], first["decoder"][k]) for k in dec)
        assert any(not torch.equal(dec[k], orig[k]) for k in dec)
        if second_ov["dec_ft"]:  # the checkpoint saved again after the session holds the restored optimizer
            resaved = torch.load(gan / "ckpt" / "latest.pt", weights_only=False)
            assert resaved["step"] == 3
            st0, st1 = first["opt_dec"]["state"], resaved["opt_dec"]["state"]
            assert st0 and st0.keys() == st1.keys()
            assert all(torch.equal(st0[i]["exp_avg"], st1[i]["exp_avg"]) for i in st0)
