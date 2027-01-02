"""CPU tests for the VAE, world model and video utilities."""

import math

import numpy as np
import pytest
import torch

from cocogoat.data.video import ClipBank, colored_moving_mnist, detect_cuts, frames_to_segments, synthetic_digits
from cocogoat.metrics.video import psnr, ssim
from cocogoat.models.vae import VAE, VAEConfig, kl_divergence
from cocogoat.models.world import WorldModel, WorldModelConfig, ema_memory


def test_vae_roundtrip_shapes_and_normalisation():
    vae = VAE(VAEConfig(channels=(16, 16, 32, 32), blocks=(1, 1, 1, 1), mid_blocks=1, heads=2, expansion=2.0))
    x = torch.rand(4, 3, 64, 64) * 2 - 1
    rec, mean, logvar, z = vae(x)
    assert rec.shape == x.shape and z.shape == (4, 16, 8, 8)
    assert kl_divergence(mean, logvar) >= 0
    vae.fit_latent_stats([x])
    zn = vae.encode_normalized(x)
    assert torch.allclose(zn.mean(dim=(0, 2, 3)), torch.zeros(16), atol=1e-4)
    assert torch.allclose(vae.denormalize(vae.normalize(z)), z, atol=1e-5)


def test_world_model_is_causal_and_starts_as_copy():
    wm = WorldModel(WorldModelConfig(latent_channels=4, latent_size=4, dim=32, depth=2, heads=4, max_frames=8))
    z = torch.randn(2, 6, 4, 4, 4)
    out = wm(z)
    assert out.shape == z.shape
    assert torch.allclose(out, z)  # zero-init head => predicts "copy last frame" at init
    with torch.no_grad():
        wm.head.weight.normal_()
    out1 = wm(z)
    z2 = z.clone()
    z2[:, 4:] += 1.0  # change the future: outputs for t < 4 must not change
    out2 = wm(z2)
    assert torch.allclose(out1[:, :4], out2[:, :4], atol=1e-5)
    assert not torch.allclose(out1[:, 4:], out2[:, 4:])
    roll = wm.rollout(z[:, :3], steps=7)  # longer than max_frames - window slides
    assert roll.shape == (2, 7, 4, 4, 4)


def test_ema_memory():
    z = torch.ones(1, 3, 2, 1, 1)
    z[:, 1:] = 0
    m = ema_memory(z, (0.5,))
    assert torch.allclose(m[0, :, 0, 0, 0], torch.tensor([1.0, 0.5, 0.25]))


def test_moving_mnist_and_clip_bank():
    seqs = colored_moving_mnist(synthetic_digits(16), n_seq=6, frames=10, size=64)
    assert seqs.shape == (6, 10, 64, 64, 3) and seqs.dtype == np.uint8 and seqs.max() > 0
    bank = ClipBank.from_sequences(seqs, device="cpu")
    clips = bank.sample_clips(5, 10)
    assert clips.shape == (5, 10, 3, 64, 64)
    starts = bank.valid_starts(10)
    assert len(starts) == 6  # exactly one 10-frame clip per 10-frame sequence


def test_cut_detection():
    rng = np.random.default_rng(0)
    a = np.full((20, 8, 8, 3), 40, np.uint8) + rng.integers(0, 3, (20, 8, 8, 3)).astype(np.uint8)
    b = np.full((20, 8, 8, 3), 200, np.uint8) + rng.integers(0, 3, (20, 8, 8, 3)).astype(np.uint8)
    frames = np.concatenate([a, b])
    assert list(detect_cuts(frames)) == [20]
    seg, train, cuts = frames_to_segments(frames, test_fraction=0.25)
    assert seg[19] != seg[20] and train.sum() == 30


def test_psnr_ssim():
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    assert torch.all(psnr(x, x) > 90)
    assert torch.allclose(ssim(x, x), torch.ones(2), atol=1e-4)
    assert torch.all(ssim(x, -x) < 0.5)


def test_stroke_f1_scores_strokes_in_place_within_one_pixel():
    from cocogoat.metrics.video import ink_mask, stroke_f1
    img = -torch.ones(2, 3, 32, 32)  # black frames with a 2 px wide bar in one channel (the digits' brightest)
    img[:, 1, 8:24, 10:12] = 1.0
    real = ink_mask(img)
    assert real.shape == (2, 1, 32, 32) and real.sum() == 2 * 16 * 2
    assert ink_mask(img * 0 - 0.6).sum() == 0  # 0.2 in [0, 1]: below the 0.25 threshold
    f1, ratio = stroke_f1(real, real)
    assert f1 == 1.0 and ratio == 1.0
    assert stroke_f1(real.roll(1, -1), real)[0] == 1.0  # a 1 px miss is inside the tolerance
    f1_2, ratio_2 = stroke_f1(real.roll(2, -1), real)  # 2 px: the bar's near column still overlaps, the far one not
    assert 0 < f1_2 < 1 and ratio_2 == 1.0
    assert f1_2 == pytest.approx(0.5)
    assert stroke_f1(real.roll(8, -1), real)[0] == 0.0
    assert stroke_f1(torch.zeros_like(real), real) == (0.0, 0.0)  # no predicted ink (a faded frame)
    thick = real | real.roll(1, -1) | real.roll(-1, -1)  # blur: right place, twice the ink
    f1_t, ratio_t = stroke_f1(thick, real)
    assert f1_t == 1.0 and ratio_t == 2.0  # the tolerance forgives 1 px of spread; ink_ratio reports it


def test_latent_generator_residual_identity_and_conditioning():
    from cocogoat.models.latent_gan import LatentGenerator, LatentGeneratorConfig

    g = LatentGenerator(LatentGeneratorConfig(latent_channels=4, latent_size=4, z_global_dim=8, w_dim=16, cond_dim=8,
                                              num_classes=3, width=16, depth=2, heads=2, expansion=2.0))
    z = torch.randn(5, 4, 4, 4)
    out = g(z, torch.randn(5, 8), torch.randint(0, 3, (5,)))
    assert out.shape == z.shape and torch.allclose(out, z)  # zero-init output => z' = z at init


def test_bulk_vae_passes_are_sized_by_pixels(monkeypatch):
    """No-grad bulk encode/decode must be split by pixel count: frame counts tuned for 64x64 run out of
    GPU memory at 256x256 (Task 5: 512 frames in one encoder pass -> a 32 GiB activation)."""
    import cocogoat.models.vae as vae_mod

    monkeypatch.setattr(vae_mod, "BULK_PIXELS", 8 * 32 * 32)          # => 8 frames per pass at 32x32
    torch.manual_seed(0)
    vae = VAE(VAEConfig(channels=(8, 8, 8, 8), blocks=(1, 1, 1, 1), mid_blocks=1, heads=2, expansion=2.0)).eval()
    seen = {"enc": [], "dec": []}
    vae.encoder.register_forward_pre_hook(lambda m, a: seen["enc"].append(a[0].shape[0]))
    vae.decoder.register_forward_pre_hook(lambda m, a: seen["dec"].append(a[0].shape[0]))
    x = torch.randn(20, 3, 32, 32)

    with torch.no_grad():
        ref_mean = vae.encode(x)[0]                                     # one pass, for reference
    seen["enc"].clear()
    vae.fit_latent_stats([x])
    assert max(seen["enc"]) <= 8
    assert torch.allclose(vae.latent_mean, ref_mean.double().mean(dim=(0, 2, 3)).float(), atol=1e-5)

    seen["enc"].clear()
    zn = vae.encode_normalized(x)
    assert max(seen["enc"]) <= 8 and zn.shape == (20, 16, 4, 4)
    assert torch.allclose(zn, vae.normalize(ref_mean), atol=1e-5)

    with torch.no_grad():
        out = vae.decode_normalized(zn)
    assert max(seen["dec"]) <= 8 and out.shape == (20, 3, 32, 32)
    seen["dec"].clear()
    zg = zn.clone().requires_grad_(True)                               # training path: one pass, graph intact
    vae.decode_normalized(zg).mean().backward()
    assert seen["dec"] == [20] and zg.grad is not None


def test_eval_length_shrinks_to_the_held_out_shots():
    import numpy as np

    from cocogoat.data.video import ClipBank
    from cocogoat.tasks.task2_world import Task2Config, fit_eval_length

    class _Log:
        def print(self, *a):
            pass

    seg = np.repeat(np.arange(10), 40)  # ten 40-frame shots
    bank = ClipBank(np.zeros((400, 8, 8, 3), np.uint8), seg, "cpu")
    cfg = Task2Config()
    cfg.eval_context, cfg.eval_horizon, cfg.clip_stride = 64, 64, 1
    fit_eval_length(cfg, bank, _Log())
    assert cfg.eval_context + cfg.eval_horizon <= 40 and abs(cfg.eval_context - cfg.eval_horizon) <= 1
    assert len(bank.valid_starts(cfg.eval_context + cfg.eval_horizon, 1)) >= 16
    cfg.eval_context, cfg.eval_horizon = 4, 8  # fits: unchanged
    fit_eval_length(cfg, bank, _Log())
    assert (cfg.eval_context, cfg.eval_horizon) == (4, 8)


def _chunked(slots: int, window: int = 4):
    from cocogoat.models.ltm import ChunkedWorldModel, LTMConfig
    from cocogoat.models.world import WorldModel, WorldModelConfig

    torch.manual_seed(0)
    cfg = WorldModelConfig(latent_channels=4, latent_size=4, dim=32, depth=2, heads=2, max_frames=2 * window,
                           rope_time=True, ltm_every=1 if slots else 0)
    wm = WorldModel(cfg).eval()
    torch.nn.init.normal_(wm.head.weight, std=0.1)  # the output head is zero-initialised (no gradient flows at init)
    if slots:  # make the memory read non-trivial (it is zero-initialised)
        for blk in wm.ltm_blocks.values():
            torch.nn.init.normal_(blk.proj.weight, std=0.1)
    return ChunkedWorldModel(wm, LTMConfig(slots=slots, window=window))


def test_chunked_teacher_forcing_matches_step_by_step_generation():
    from cocogoat.models.world import ema_memory

    runner = _chunked(slots=0)
    z = torch.randn(2, 13, 4, 4, 4)
    preds = []
    runner.teacher_forced(z, z, backward_fn=lambda loss: preds.append(None))
    # reference: predict frame t+1 one step at a time from frames [s - W, t], s = start of t's chunk
    mem = ema_memory(z, runner.wm.cfg.ema_decays)
    with torch.no_grad():
        ref = torch.stack([runner.wm(z[:, max(0, 4 * (t // 4) - 4):t + 1],
                                     memory=mem[:, max(0, 4 * (t // 4) - 4):t + 1])[:, -1] for t in range(12)], dim=1)
        bank = runner.new_bank(z)
        chunked = torch.cat([runner.step_chunk(z, mem, s, min(s + 4, 12), bank) for s in range(0, 12, 4)], dim=1)
    assert torch.allclose(chunked, ref, atol=1e-5)
    # rollout of one step equals the teacher-forced prediction of the next frame
    with torch.no_grad():
        one = runner.rollout(z[:, :9], 1)
    assert torch.allclose(one[:, 0], ref[:, 8], atol=1e-5)


def test_surprise_memory_keeps_the_most_surprising_frames():
    from cocogoat.models.ltm import SurpriseMemory

    bank = SurpriseMemory(1, 2, (1, 1, 1), decay=1.0, device="cpu")
    z = torch.arange(5.0).view(1, 5, 1, 1, 1)
    bank.write(z, torch.arange(5), torch.tensor([[0.1, 3.0, 0.2, 2.0, 0.5]]), now=4)
    assert sorted(bank.z.flatten().tolist()) == [1.0, 3.0]
    bank.write(z[:, :1] + 10, torch.tensor([5]), torch.tensor([[2.5]]), now=5)
    assert sorted(bank.z.flatten().tolist()) == [1.0, 10.0]
    # with decay, an old surprise loses to a slightly smaller fresh one
    bank2 = SurpriseMemory(1, 1, (1, 1, 1), decay=0.5, device="cpu")
    bank2.write(z[:, :1], torch.tensor([0]), torch.tensor([[1.0]]), now=0)
    bank2.write(z[:, 1:2], torch.tensor([10]), torch.tensor([[0.5]]), now=10)
    assert bank2.z.flatten().tolist() == [1.0]


def test_long_term_memory_changes_predictions_and_gets_gradients():
    runner = _chunked(slots=2)
    z = torch.randn(2, 13, 4, 4, 4)
    runner.teacher_forced(z, z, backward_fn=lambda loss: loss.backward())
    g = sum(p.grad.abs().sum() for p in runner.wm.ltm_blocks.parameters() if p.grad is not None)
    assert g > 0
    assert runner.last_stats["ltm_fill"] == 1.0
    with torch.no_grad():
        a = runner.rollout(z[:, :9], 4)
        runner.cfg.slots = 0  # same weights, memory read switched off
        b = runner.rollout(z[:, :9], 4)
    assert not torch.allclose(a, b)


def test_memory_rollout_matches_teacher_forcing_at_chunk_boundaries():
    """With memory on, the first generated frame equals the teacher-forced prediction (same bank, same context)."""
    runner = _chunked(slots=2)
    z = torch.randn(2, 13, 4, 4, 4)
    from cocogoat.models.world import ema_memory

    with torch.no_grad():
        runner.teacher_forced(z, z)
        for T0 in (5, 8, 9, 12):  # generation starts mid-chunk and at a chunk boundary
            one = runner.rollout(z[:, :T0], 1)
            # teacher-forced reference for the prediction made at frame T0-1
            bank = runner.new_bank(z)
            mem = ema_memory(z, runner.wm.cfg.ema_decays)
            from cocogoat.models.ltm import surprise
            ref = None
            for start in range(0, 12, 4):
                end = min(start + 4, 12)
                pred = runner.step_chunk(z, mem, start, end, bank)
                if start <= T0 - 1 < end:
                    ref = pred[:, T0 - 1 - start]
                    break
                tgt = z[:, start + 1:end + 1]
                bank.write(tgt, torch.arange(start + 1, end + 1), surprise(pred, tgt), now=end)
            assert torch.allclose(one[:, 0], ref, atol=1e-5), T0


def test_wm_eval_compares_against_a_decoded_copy_baseline(tmp_path):
    """The 'copy last frame' baseline must go through the same VAE decoder as the model.

    A freshly initialised world model predicts exactly "copy the last latent" (zero-init head), so its
    decoded predictions must score exactly like the decoded-copy baseline. The raw-pixel copy is kept as
    a separate, clearly named reference (it is not reachable by any latent model).
    """
    from cocogoat.tasks.task2_world import Task2Config, evaluate_world_model, write_wm_report
    from cocogoat.train import RunDir

    torch.manual_seed(0)
    vae = VAE(VAEConfig(channels=(8, 8, 16, 16), blocks=(1, 1, 1, 1), mid_blocks=1, heads=2, expansion=2.0)).eval()
    wm = WorldModel(WorldModelConfig(latent_channels=16, latent_size=4, dim=32, depth=1, heads=4, max_frames=8)).eval()
    cfg = Task2Config()
    cfg.resolution, cfg.eval_context, cfg.eval_horizon = 32, 3, 4
    cfg.metrics, cfg.amp, cfg.gif_clips = "random", False, 0
    clips = torch.rand(2, 7, 3, 32, 32) * 2 - 1
    rd = RunDir(tmp_path)
    m = evaluate_world_model(cfg, vae, wm, clips, torch.device("cpu"), rd, "t")
    for k in ("psnr", "ssim", "lpips"):
        assert f"copydec_{k}" in m and f"copypix_{k}" in m and f"model_{k}" in m
        assert np.allclose(m[f"model_{k}"], m[f"copydec_{k}"], atol=1e-4), k
    write_wm_report(rd, m)
    report = (tmp_path / "report.md").read_text()
    assert "decoded copy" in report and "pixel copy" in report


def test_paired_bootstrap_ci_detects_a_consistent_difference():
    from cocogoat.tasks.task2_1_ltm import paired_bootstrap_ci

    rng = np.random.default_rng(0)
    base = rng.normal(20, 3, size=64)           # large between-clip spread
    better = base + 0.3 + rng.normal(0, 0.1, 64)  # small but consistent per-clip gain
    mean, lo, hi = paired_bootstrap_ci(base, better)
    assert 0.25 < mean < 0.35 and lo > 0        # paired test sees it despite the spread
    noise = base + rng.normal(0, 0.5, 64)
    _, lo2, hi2 = paired_bootstrap_ci(base, noise)
    assert lo2 < 0 < hi2                        # pure noise: interval straddles zero


def _saved_bytes(fn):
    """Bytes of the tensors autograd saves for backward while running fn (deduplicated by storage)."""
    seen = {}

    def pack(t):
        s = t.untyped_storage()
        seen[(s.data_ptr(), s.nbytes())] = s.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, sum(seen.values())


def test_world_model_rollout_checkpointing_is_exact_and_saves_memory():
    """Task 5 ran out of GPU memory because every rollout step keeps the activations of the whole window.
    Gradient checkpointing must keep outputs/gradients identical and cut the saved activations."""
    torch.manual_seed(0)
    wm = WorldModel(WorldModelConfig(latent_channels=4, latent_size=8, patch=2, dim=64, depth=3, heads=4,
                                     max_frames=8, cond_dim=8, noise_dim=4))
    torch.nn.init.normal_(wm.head.weight, std=0.02)
    ctx = torch.randn(2, 4, 4, 8, 8, requires_grad=True)
    c = torch.randn(2, 8)

    def rollout():
        torch.manual_seed(1)  # same per-frame noise in both runs
        seq = ctx
        for _ in range(4):
            seq = torch.cat([seq, wm(seq[:, -8:], c)[:, -1:]], dim=1)
        return seq[:, 4:]

    ref, b_ref = _saved_bytes(rollout)
    ref.square().mean().backward()
    g_ref = [ctx.grad.clone()] + [p.grad.clone() for p in wm.parameters()]
    ctx.grad = None
    wm.zero_grad(set_to_none=True)
    wm.grad_checkpoint = True
    out, b_ck = _saved_bytes(rollout)
    out.square().mean().backward()
    g_ck = [ctx.grad] + [p.grad for p in wm.parameters()]
    assert torch.allclose(out, ref, atol=1e-6)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g_ref, g_ck))
    assert b_ck < 0.35 * b_ref, (b_ck, b_ref)


def test_decoder_checkpointing_is_exact_and_saves_memory():
    torch.manual_seed(0)
    vae = VAE(VAEConfig(channels=(8, 16, 16), blocks=(1, 1, 1), mid_blocks=2, heads=2, expansion=2.0)).eval()
    vae.requires_grad_(False)  # frozen decoder, gradient w.r.t. the latent (latent-GAN generator step)
    z = torch.randn(2, 16, 8, 8, requires_grad=True)
    ref, b_ref = _saved_bytes(lambda: vae.decode_normalized(z))
    ref.square().mean().backward()
    g_ref = z.grad.clone()
    z.grad = None
    vae.decoder.grad_checkpoint = True
    out, b_ck = _saved_bytes(lambda: vae.decode_normalized(z))
    out.square().mean().backward()
    assert torch.allclose(out, ref, atol=1e-6) and torch.allclose(z.grad, g_ref, atol=1e-6)
    assert b_ck < 0.35 * b_ref, (b_ck, b_ref)


def test_world_model_dropout_is_off_by_default_and_only_active_in_training():
    torch.manual_seed(0)
    base = dict(latent_channels=4, latent_size=4, dim=32, depth=2, heads=4, max_frames=8)
    z = torch.randn(2, 6, 4, 4, 4)
    # default: no dropout anywhere -> train and eval modes give identical outputs
    wm0 = WorldModel(WorldModelConfig(**base))
    with torch.no_grad():
        wm0.head.weight.normal_()  # leave the "copy" initialisation so the blocks matter
    assert WorldModelConfig().dropout == 0.0
    assert torch.equal(wm0.train()(z), wm0.eval()(z))
    # dropout > 0: stochastic in training mode only; same weights load across configs
    wm1 = WorldModel(WorldModelConfig(**base, dropout=0.5))
    wm1.load_state_dict(wm0.state_dict())
    wm1.train()
    a, b = wm1(z), wm1(z)
    assert not torch.allclose(a, b)
    a.square().mean().backward()
    assert all(p.grad is not None for p in wm1.blocks.parameters() if p.requires_grad)
    wm1.eval()
    with torch.no_grad():
        assert torch.equal(wm1(z), wm1(z))
        assert torch.allclose(wm1(z), wm0.eval()(z), atol=1e-6)


def _shots(lengths, seed=0):
    """Consecutive shots, one flat grey level per shot (+ small noise) -> uint8 frames (N, 8, 8, 3)."""
    rng = np.random.default_rng(seed)
    parts = [np.full((n, 8, 8, 3), 30 + (i * 67) % 200, np.uint8) + rng.integers(0, 3, (n, 8, 8, 3)).astype(np.uint8)
             for i, n in enumerate(lengths)]
    return np.concatenate(parts)


def test_validation_block_is_cut_from_the_end_of_training_on_shot_boundaries():
    from cocogoat.data.video import validation_block

    frames = _shots([10, 20, 20, 20, 15, 10, 5])            # cuts at 10, 30, 50, 70, 85, 95; 100 frames
    seg, train, cuts = frames_to_segments(frames, test_fraction=0.1)
    assert list(cuts) == [10, 30, 50, 70, 85, 95] and train.sum() == 90
    test = ~train
    seg, val = validation_block(seg, train, cuts, fraction=0.2)
    # whole shots, ending at the last cut before the test split (the shot 85..94 straddles the split)
    assert list(np.flatnonzero(val)) == list(range(70, 85))
    train = train & ~val
    assert set(seg[train]).isdisjoint(seg[val]) and set(seg[val]).isdisjoint(seg[test])
    assert seg[69] != seg[85]                                 # train frames on both sides never join in a clip
    assert not validation_block(*frames_to_segments(frames, test_fraction=0.1), fraction=0.0)[1].any()
    # a single long shot: no cut to align to -> a plain block of the requested size, still never joined
    seg1, train1, cuts1 = frames_to_segments(_shots([100]), test_fraction=0.1)
    seg1, val1 = validation_block(seg1, train1, cuts1, fraction=0.2)
    assert list(np.flatnonzero(val1)) == list(range(70, 90)) and seg1[69] != seg1[70]


def test_video_banks_hold_out_a_validation_block():
    from cocogoat.tasks.task2_world import video_banks

    frames = _shots([10, 20, 20, 20, 15, 10, 5])
    train, val, test, info = video_banks(frames, val_fraction=0.2, device="cpu")
    assert (len(train), len(val), len(test)) == (75, 15, 10)
    assert info["train_frames"] == 75 and info["val_frames"] == 15 and info["test_frames"] == 10
    assert len(val.valid_starts(15)) == 1 and len(val.valid_starts(16)) == 0   # one whole 15-frame shot
    train0, val0, _, _ = video_banks(frames, val_fraction=0.0, device="cpu")
    assert val0 is None and len(train0) == 90


def test_step_profiler_writes_one_table_per_phase_and_counts_the_steps_it_profiled(tmp_path):
    from cocogoat.tasks.common import StepProfiler

    x = torch.randn(64, 64)
    prof = StepProfiler(tmp_path, steps=2, device=torch.device("cpu"), skip=1)
    for phase, n in (("critic_off", 5), ("critic_on", 2)):  # the second phase ends after 1 profiled step
        for _ in range(n):
            prof.step(phase)
            x = torch.tanh(x @ x)
    prof.close()
    off = (tmp_path / "profile_critic_off.txt").read_text()
    on = (tmp_path / "profile_critic_on.txt").read_text()
    assert off.startswith("2 steps of phase 'critic_off' after 1 warm-up steps")
    assert on.startswith("1 step of phase 'critic_on' after 1 warm-up steps")
    assert "aten::mm" in off and "aten::tanh" in on
    StepProfiler(tmp_path / "off", steps=0, device=torch.device("cpu")).step("critic_on")
    assert not (tmp_path / "off").exists()  # steps = 0: no profiling, no files


def test_vae_stage_writes_a_profile_when_asked(tmp_path):
    import cocogoat.tasks.task2_world as t2

    cfg = t2.smoke_config(t2.Task2Config())
    cfg.run_root, cfg.dataset, cfg.device, cfg.stage = str(tmp_path), "mmnist", "cpu", "vae"
    cfg.max_steps, cfg.vae_profile_steps = 10, 2  # smoke: the critic is on from the start; 8 warm-up steps
    t2.run(cfg)
    (table,) = tmp_path.rglob("profile_critic_on.txt")
    text = table.read_text()
    assert text.startswith("2 steps of phase 'critic_on'") and "aten::" in text
    assert not list(tmp_path.rglob("profile_critic_off.txt"))


def test_best_world_model_is_chosen_on_validation_clips_not_test_clips(tmp_path, monkeypatch):
    """wm_best.pt must follow the validation score; the test clips only report."""
    import json

    import cocogoat.tasks.task2_world as t2

    cfg = t2.smoke_config(t2.Task2Config())
    cfg.run_root, cfg.dataset, cfg.device, cfg.stage = str(tmp_path), "mmnist", "cpu", "vae"
    t2.run(cfg)                                                # tiny VAE for the world-model stage
    val_scores = iter([5.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0, 9.5])  # best at the 2nd evaluation
    monkeypatch.setattr(t2, "validation_score", lambda *a, **k: next(val_scores))
    real_eval = t2.evaluate_world_model
    test_scores = iter([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])  # test keeps improving: must not decide

    def fake_eval(*a, **k):
        m = real_eval(*a, **k)
        s = next(test_scores)
        m["model_latent_mse"] = [s] * len(m["model_latent_mse"])
        return m

    monkeypatch.setattr(t2, "evaluate_world_model", fake_eval)
    cfg.stage, cfg.max_steps, cfg.eval_minutes = "wm", 3, 0.0
    t2.run(cfg)
    wm_dir = tmp_path / "mmnist" / "wm"
    best = torch.load(wm_dir / "wm_best.pt", map_location="cpu", weights_only=False)
    assert best["val_score"] == 3.0 and best["step"] == 2
    summary = json.loads((wm_dir / "wm_best_val_metrics.json").read_text())
    assert summary["step"] == 2 and summary["val_score"] == 3.0 and "model_latent_mse" in summary


def test_world_model_is_only_given_temporal_positions_that_training_supervises():
    """Training on clip_len-frame clips supervises outputs 0..clip_len-2; rollouts must stay on those positions.

    The Colab run had max_frames = eval_context + 1 = 65 with 16-frame clips: pos_t rows 15..64 never got a
    gradient, yet every evaluation prediction came from one of them.
    """
    import cocogoat.tasks.task2_world as t2

    cfg = t2.Task2Config()
    cfg.clip_len, cfg.rollout_k, cfg.rollout_fraction, cfg.amp = 8, 3, 0.5, False
    cfg.wm = WorldModelConfig(latent_channels=4, latent_size=4, dim=32, depth=1, heads=2,
                              max_frames=cfg.clip_len - 1)  # what train_world_model sets
    torch.manual_seed(0)
    wm = WorldModel(cfg.wm)
    torch.nn.init.normal_(wm.head.weight, std=0.02)  # the zero-init head would block every input gradient
    z = torch.randn(4, cfg.clip_len, 4, 4, 4)
    loss, stats = t2.world_model_loss(cfg, wm, z, z, torch.device("cpu"))
    loss.backward()
    assert {"tf_mse", "rollout_mse"} <= set(stats)
    trained = wm.pos_t.grad.abs().sum(dim=1) > 0
    assert trained.all(), f"untrained positions: {(~trained).nonzero().flatten().tolist()}"

    seen = []
    orig = wm.forward
    wm.forward = lambda x, *a, **k: (seen.append(x.shape[1]), orig(x, *a, **k))[1]
    with torch.no_grad():
        wm.eval().rollout(torch.randn(1, 3 * cfg.clip_len, 4, 4, 4), 5)  # far longer context than a clip
    assert max(seen) == cfg.wm.max_frames == len(trained)


def test_task2_sizes_the_world_model_window_to_the_training_clips(tmp_path):
    import cocogoat.tasks.task2_world as t2

    cfg = t2.smoke_config(t2.Task2Config())
    cfg.run_root, cfg.dataset, cfg.device, cfg.stage = str(tmp_path), "mmnist", "cpu", "all"
    cfg.max_steps, cfg.eval_minutes = 2, 1e9  # only the final evaluation (it writes wm_best.pt)
    t2.run(cfg)
    best = torch.load(tmp_path / "mmnist" / "wm" / "wm_best.pt", map_location="cpu", weights_only=False)
    assert best["wm_config"]["max_frames"] == cfg.clip_len - 1


def test_asymmetric_vae_widens_only_the_decoder():
    import dataclasses

    base = dict(channels=(16, 16, 32), blocks=(1, 1, 1), mid_blocks=1, heads=2, expansion=2.0, latent_channels=8)
    sym = VAE(VAEConfig(**base))
    asym = VAE(VAEConfig(**base, decoder_channels=(32, 32, 64), decoder_blocks=(1, 2, 2)))
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    rec, _, _, z = asym(x)
    assert rec.shape == x.shape and z.shape == sym(x)[3].shape == (2, 8, 8, 8)   # same latent space
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(asym.encoder) == n(sym.encoder) and n(asym.decoder) > 2 * n(sym.decoder)
    # configs saved before the option existed load unchanged (decoder = mirror of the encoder)
    old = {k: v for k, v in dataclasses.asdict(VAEConfig(**base)).items() if not k.startswith("decoder_")}
    assert n(VAE(VAEConfig(**old)).decoder) == n(sym.decoder)


def test_resize_up_has_no_sub_pixel_pattern_and_keeps_the_latent_space():
    from cocogoat.nn import ResidualUp, ResizeUp

    torch.manual_seed(0)
    x = torch.ones(1, 32, 8, 8) * torch.randn(1, 32, 1, 1)  # spatially constant input
    inner = (slice(None), slice(None), slice(2, -2), slice(2, -2))  # away from the zero-padded borders
    assert ResizeUp(32, 16)(x)[inner].std(dim=(2, 3)).max() < 1e-5  # constant in, constant out
    assert ResidualUp(32, 16)(x)[inner].std(dim=(2, 3)).max() > 1e-2  # sub-pixel weights: 2x2-periodic output
    up = ResizeUp(32, 16)
    torch.nn.init.zeros_(up.conv.weight)
    y = torch.randn(2, 32, 4, 4)
    ref = torch.nn.functional.interpolate(y, scale_factor=2, mode="nearest").view(2, 16, 2, 8, 8).mean(2)
    assert torch.allclose(up(y), ref)  # shortcut: channel-group mean of the nearest-neighbour up-sampled map
    assert ResizeUp(16, 32)(y[:, :16]).shape == (2, 32, 8, 8)
    base = dict(channels=(16, 16, 32), blocks=(1, 1, 1), mid_blocks=1, heads=2, expansion=2.0, latent_channels=8)
    vae = VAE(VAEConfig(**base, up="resize"))
    xi = torch.rand(2, 3, 32, 32) * 2 - 1
    rec, _, _, z = vae(xi)
    assert rec.shape == xi.shape and z.shape == (2, 8, 8, 8)  # same latent space as the default decoder
    assert sum(isinstance(m, ResizeUp) for m in vae.decoder.modules()) == 2
    assert VAEConfig(**base).up == "subpixel"  # configs saved before the option existed load unchanged


def test_grn_matches_convnext_v2_starts_as_identity_and_is_opt_in():
    import torch.nn.functional as F

    from cocogoat.nn import GRN, ConvNeXtBlock

    torch.manual_seed(0)
    x = torch.randn(2, 6, 5, 7)
    g = GRN(6)
    assert torch.equal(g(x), x)  # gamma = beta = 0 at init: the identity
    torch.nn.init.normal_(g.gamma)
    torch.nn.init.normal_(g.beta)
    xl = x.permute(0, 2, 3, 1)  # the published channels-last code (facebookresearch/ConvNeXt-V2, models/utils.py)
    gx = torch.norm(xl, p=2, dim=(1, 2), keepdim=True)
    nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
    ref = (g.gamma * (xl * nx) + g.beta + xl).permute(0, 3, 1, 2)
    assert torch.allclose(g(x), ref, atol=1e-5)
    # in the block, GRN acts on the expanded features after GELU, before the projection
    blk = ConvNeXtBlock(8, 2.0, 3, grn=True)
    for p in (blk.gamma, blk.grn.gamma, blk.grn.beta):
        torch.nn.init.normal_(p)
    y = torch.randn(2, 8, 6, 6)
    h = blk.pw2(blk.grn(F.gelu(blk.pw1(blk.norm(blk.dw(y))))))
    assert torch.allclose(blk(y), y + blk.gamma[:, None, None] * h, atol=1e-5)
    # until GRN's weights move, a block with GRN computes what the same block without it computes
    plain, with_grn = ConvNeXtBlock(8, 2.0, 3), ConvNeXtBlock(8, 2.0, 3, grn=True)
    torch.nn.init.normal_(plain.gamma)
    missing = with_grn.load_state_dict(plain.state_dict(), strict=False).missing_keys
    assert sorted(missing) == ["grn.beta", "grn.gamma"]
    assert torch.allclose(with_grn(y), plain(y), atol=1e-6)
    # VAE option: GRN in every ConvNeXt block, encoder and decoder; same latent space; off by default
    base = dict(channels=(16, 16, 32), blocks=(1, 1, 1), mid_blocks=1, heads=2, expansion=2.0, latent_channels=8)
    vae = VAE(VAEConfig(**base, grn=True))
    n_blocks = sum(isinstance(m, ConvNeXtBlock) for m in vae.modules())
    assert n_blocks > 0 and sum(isinstance(m, GRN) for m in vae.modules()) == n_blocks
    assert any(isinstance(m, GRN) for m in vae.encoder.modules())
    assert any(isinstance(m, GRN) for m in vae.decoder.modules())
    rec, _, _, z = vae(torch.rand(2, 3, 32, 32) * 2 - 1)
    assert rec.shape == (2, 3, 32, 32) and z.shape == (2, 8, 8, 8)
    assert VAEConfig(**base).grn is False and not any(isinstance(m, GRN) for m in VAE(VAEConfig(**base)).modules())


def test_tasks_3_and_5_train_resize_vaes_and_saved_vaes_keep_their_up_sampler(tmp_path):
    import dataclasses

    from cocogoat.models.vae import load_vae
    from cocogoat.nn import ResidualUp, ResizeUp
    from cocogoat.tasks import task3_latent_gan as t3
    from cocogoat.tasks import task5_world_gan as t5
    from cocogoat.tasks.task2_world import Task2Config

    assert t3._vae_stage_defaults().vae.up == t3.Task3Config().vae_stage.vae.up == "resize"
    assert t5._vae_stage().vae.up == t5.Task5Config().vae_stage.vae.up == "resize"
    assert t3.smoke_config(t3.Task3Config()).vae_stage.vae.up == "resize"  # smoke runs test the same decoder
    assert t5.smoke_config(t5.Task5Config()).vae_stage.vae.up == "resize"
    assert Task2Config().vae.up == "subpixel"  # Task 2 reuses its finished VAEs
    base = dict(channels=(16, 16, 32), blocks=(1, 1, 1), mid_blocks=1, heads=2, expansion=2.0, latent_channels=8)
    for up, cls in (("resize", ResizeUp), (None, ResidualUp)):
        cfg = VAEConfig(**base, **({"up": up} if up else {}))
        saved = dataclasses.asdict(cfg)
        if up is None:
            saved.pop("up")  # a checkpoint saved before the field existed (712b8fb)
        torch.save({"vae": VAE(cfg).state_dict(), "vae_config": saved}, tmp_path / "vae.pt")
        ups = [m for m in load_vae(str(tmp_path / "vae.pt")).decoder.modules() if isinstance(m, (ResizeUp, ResidualUp))]
        assert len(ups) == 2 and all(isinstance(m, cls) for m in ups)


def test_task1_smoke_run_with_its_opt_in_options_goes_end_to_end(tmp_path, monkeypatch):
    """Class-conditional run with the class phased in and same-class minibatch-std groups: trains, evaluates, and
    exports the best checkpoint with the class scale it was evaluated at (the scale is not part of the weights).
    The final evaluation uses 4x the periodic sample count (as on Colab: 50k vs 10k) and must not replace the best
    periodic checkpoint."""
    import json

    import numpy as np

    import cocogoat.tasks.task1_gan64 as t1

    monkeypatch.setattr(t1, "LOCAL_CACHE", tmp_path / "cache")
    tiles, sample = [], t1.GPUImageBank.sample

    def recording_sample(self, batch, generator=None, tile_classes=0):
        tiles.append(tile_classes)
        return sample(self, batch, generator, tile_classes)

    monkeypatch.setattr(t1.GPUImageBank, "sample", recording_sample)
    arr = tmp_path / "images.npy"
    np.save(arr, np.random.default_rng(0).integers(0, 256, (96, 64, 64, 3), dtype=np.uint8))
    run = tmp_path / "task1_smoke"
    t1.main(["--smoke", "--dataset", "array", "--data_path", str(arr), "--num_clusters", "4", "--run_dir", str(run),
             "--device", "cpu", "--override",
             '{"cond_transition": [0.0, 1.0], "mbstd_same_class": true, "eval_n": 32, "final_eval_n": 128}'])
    assert tiles.count(4) == 2 * 9  # both batches of each of the 9 steps fill the critic's groups of 4 by class
    summary = json.loads((run / "final_metrics.json").read_text())
    assert summary["num_classes"] == 4 and np.isfinite(summary["final"]["fid"])
    logs = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in logs if r.get("kind") == "train"]
    assert train and all(0.0 <= r["cond_scale"] < 1.0 for r in train)  # 9 steps stay early in the time budget
    assert all("img/d_loss_c" in r for r in train)  # the critic scores the class on its own branch
    best = torch.load(run / "ckpt" / "best_G_ema.pt", weights_only=False)
    exported = torch.load(run / "G_ema_best.pt", weights_only=False)
    assert 0.0 <= best["cond_scale"] < 1.0 and exported["cond_scale"] == best["cond_scale"]
    assert best["metrics"]["tag"] == "periodic" and exported["metrics"]["n_fake"] == 128
    assert "cond_scale" in torch.load(run / "G_ema_final.pt", weights_only=False)


def test_task3_smoke_run_goes_end_to_end(tmp_path, monkeypatch):
    """VAE stage (resize decoder, half-side crops as in the full run, adversarial phase with vae_backward), latent
    encoding, latent GAN, final eval."""
    import json

    import numpy as np

    import cocogoat.tasks.task1_gan64 as t1
    import cocogoat.tasks.task2_world as t2
    import cocogoat.tasks.task3_latent_gan as t3

    monkeypatch.setattr(t1, "LOCAL_CACHE", tmp_path / "cache")
    crops, random_crops = [], t2.random_crops

    def recording_crops(x, size):
        crops.append((x.shape[-1], size))
        return random_crops(x, size)

    monkeypatch.setattr(t2, "random_crops", recording_crops)
    arr = tmp_path / "images.npy"
    np.save(arr, np.random.default_rng(0).integers(0, 256, (120, 64, 64, 3), dtype=np.uint8))
    run = tmp_path / "task3_smoke"
    t3.main(["--smoke", "--dataset", "array", "--data_path", str(arr), "--labels", "none", "--run_dir", str(run),
             "--device", "cpu", "--override", '{"eval_n": 32, "final_eval_n": 128}'])
    assert (run / "vae" / "DONE").exists() and (run / "gan" / "DONE").exists()
    assert torch.load(run / "vae" / "vae.pt", weights_only=False)["vae_config"]["up"] == "resize"
    assert crops and set(crops) == {(64, 32)}  # every VAE training batch was cropped, to half the side
    summary = json.loads((run / "gan" / "final_metrics.json").read_text())
    final = summary["final"]
    assert all(np.isfinite(final[k]) for k in ("fid", "vs_decoded_fid", "vae_floor_fid"))
    # the best periodic checkpoint is exported with a full evaluation; the (larger) final one does not replace it
    best = torch.load(run / "gan" / "ckpt" / "best_G_ema.pt", weights_only=False)
    assert best["metrics"]["tag"] == "periodic"
    assert summary["best"]["n_fake"] == 128 and summary["best"]["periodic_fid"] == best["metrics"]["fid"]
    assert (run / "gan" / "G_ema_best.pt").exists() and (run / "gan" / "samples" / "best.png").exists()
    # by default the GAN stage fine-tunes the decoder against real pixels (the user's decision, 2 January 2027;
    # tests/test_task3_decoder_ft.py), so the exports carry it and the held-out reconstructions are scored
    assert summary["decoder_fine_tuned"] and "decoder" in torch.load(run / "gan" / "G_ema_final.pt", weights_only=False)
    assert np.isfinite(final["rec_fid"]) and np.isfinite(final["rec_psnr"])


def test_an_incompatible_checkpoint_is_archived_without_loading_any_of_it(tmp_path):
    from types import SimpleNamespace

    from cocogoat.tasks.common import load_compatible

    base = dict(channels=(16, 16, 32), blocks=(1, 1, 1), mid_blocks=1, heads=2, expansion=2.0, latent_channels=8)
    torch.manual_seed(0)
    old = VAE(VAEConfig(**base))  # sub-pixel decoder
    torch.manual_seed(1)
    new = VAE(VAEConfig(**base, up="resize"))
    enc_before = {k: v.clone() for k, v in new.encoder.state_dict().items()}
    (tmp_path / "ckpt").mkdir()
    torch.save({"vae": old.state_dict()}, tmp_path / "ckpt" / "latest.pt")
    rd = SimpleNamespace(path=tmp_path, print=lambda *a: None)
    assert not load_compatible(rd, {"vae": new}, {"vae": old.state_dict()})
    assert not (tmp_path / "ckpt" / "latest.pt").exists() and list((tmp_path / "ckpt").glob("incompatible_*.pt"))
    assert all(torch.equal(v, enc_before[k]) for k, v in new.encoder.state_dict().items())  # nothing loaded
    with pytest.raises(RuntimeError):  # a plain strict load fails too, but only after copying what matches:
        new.load_state_dict(old.state_dict())
    assert torch.equal(new.encoder.state_dict()["stem.weight"], old.encoder.state_dict()["stem.weight"])
    same = VAE(VAEConfig(**base))
    assert load_compatible(rd, {"vae": same}, {"vae": old.state_dict()})  # a matching checkpoint loads
    assert all(torch.equal(v, old.state_dict()[k]) for k, v in same.state_dict().items())


def test_a_checkpoint_whose_optimizer_groups_differ_is_archived_before_any_model_loads(tmp_path):
    """An optimizer whose parameter groups changed since the checkpoint (Task 5's wm_lr_mult splits opt_G in two)
    cannot take the saved state. load_compatible finds that before loading anything: the fresh start it announces
    must not keep the checkpoint's weights beside new optimizers. The same grouping still loads."""
    from types import SimpleNamespace

    from cocogoat.tasks.common import load_compatible

    torch.manual_seed(0)
    a, b = torch.nn.Linear(3, 3), torch.nn.Linear(3, 2)
    saved = {"a": a.state_dict(), "b": b.state_dict(),
             "opt": torch.optim.Adam(list(a.parameters()) + list(b.parameters()), lr=1e-3).state_dict()}
    torch.manual_seed(1)
    a2, b2 = torch.nn.Linear(3, 3), torch.nn.Linear(3, 2)
    before = {k: v.clone() for k, v in a2.state_dict().items()}
    (tmp_path / "ckpt").mkdir()
    torch.save(saved, tmp_path / "ckpt" / "latest.pt")
    rd = SimpleNamespace(path=tmp_path, print=lambda *x: None)
    two_groups = torch.optim.Adam([{"params": a2.parameters()}, {"params": b2.parameters()}], lr=1e-3)
    assert not load_compatible(rd, {"a": a2, "b": b2, "opt": two_groups}, saved)
    assert list((tmp_path / "ckpt").glob("incompatible_*.pt"))
    assert all(torch.equal(v, before[k]) for k, v in a2.state_dict().items()), "a model was loaded"
    resized = torch.optim.Adam([{"params": [a2.weight]}, {"params": [a2.bias, *b2.parameters()]}], lr=1e-3)
    saved2 = {**saved, "opt": torch.optim.Adam([{"params": [a.weight, a.bias]}, {"params": list(b.parameters())}],
                                               lr=1e-3).state_dict()}
    assert not load_compatible(rd, {"a": a2, "b": b2, "opt": resized}, saved2)  # same count, other sizes
    assert all(torch.equal(v, before[k]) for k, v in a2.state_dict().items()), "a model was loaded"
    one_group = torch.optim.Adam(list(a2.parameters()) + list(b2.parameters()), lr=1e-3)
    assert load_compatible(rd, {"a": a2, "b": b2, "opt": one_group}, saved)
    assert torch.equal(a2.weight, a.weight) and torch.equal(b2.bias, b.bias)


@pytest.mark.parametrize("change", ["decoder", "crop"])
def test_vae_stage_starts_over_when_its_checkpoint_has_another_architecture(tmp_path, change):
    """A VAE stage interrupted under the old settings, resumed after the post-mortem's changes (resize decoder;
    crop training, whose critic is built at the crop size): the checkpoint is archived and the stage starts over."""
    import cocogoat.tasks.task2_world as t2

    cfg = t2.smoke_config(t2.Task2Config())
    cfg.run_root, cfg.dataset, cfg.device, cfg.stage = str(tmp_path), "mmnist", "cpu", "vae"
    t2.run(cfg)  # Task 2's sub-pixel decoder, whole frames
    (latest,) = tmp_path.rglob("ckpt/latest.pt")
    vae_dir = latest.parent.parent
    (vae_dir / "DONE").unlink()  # as if the stage had been interrupted
    if change == "decoder":
        cfg.vae.up = "resize"
    else:
        cfg.vae_crop = cfg.resolution // 2
    t2.run(cfg)
    assert list((vae_dir / "ckpt").glob("incompatible_*.pt"))
    if change == "decoder":
        assert torch.load(vae_dir / "vae.pt", weights_only=False)["vae_config"]["up"] == "resize"
    assert torch.load(vae_dir / "ckpt" / "latest.pt", weights_only=False)["step"] > 0  # the new run's own steps
    assert (vae_dir / "DONE").exists()


def test_cached_rollout_matches_the_full_recompute_with_fewer_flops():
    from torch.utils.flop_counter import FlopCounterMode

    def recompute(wm, ctx, steps, c, noise):  # what rollout() does while the sequence fits the window
        seq, preds = ctx, []
        for _ in range(steps):
            nxt = wm(seq, c, noise=None if noise is None else noise[:, :seq.shape[1]])[:, -1:]
            preds.append(nxt)
            seq = torch.cat([seq, nxt], dim=1)
        return torch.cat(preds, dim=1)

    # learned positions; conditioning + per-frame noise; rotary positions with a sliding window past max_frames
    for rope, window, cond_dim, noise_dim, steps in [(False, 0, 0, 0, 4), (False, 0, 8, 4, 4), (True, 3, 0, 0, 6)]:
        torch.manual_seed(0)
        wm = WorldModel(WorldModelConfig(latent_channels=4, latent_size=4, patch=2, dim=32, depth=2, heads=2,
                                         max_frames=7, cond_dim=cond_dim, noise_dim=noise_dim, rope_time=rope,
                                         time_window=window))
        with torch.no_grad():  # move off the zero-initialised head and gates, which would hide any mismatch
            for p in wm.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        ctx = torch.randn(2, 4, 4, 4, 4)
        c = torch.randn(2, cond_dim) if cond_dim else None
        noise = torch.randn(2, 4 + steps - 1, wm.n_tokens, noise_dim) if noise_dim else None
        ref = recompute(wm, ctx, steps, c, noise)
        out = wm.rollout_cached(ctx, steps, c, noise)
        assert torch.allclose(out, ref, atol=1e-5), (rope, window, float((out - ref).abs().max()))
        # gradients through the rollout (training uses it with grad), with and without block checkpointing
        ref.square().sum().backward()
        g_ref = {n: p.grad.clone() for n, p in wm.named_parameters() if p.grad is not None}
        for ck in (False, True):
            wm.zero_grad(set_to_none=True)
            wm.grad_checkpoint = ck
            wm.rollout_cached(ctx, steps, c, noise).square().sum().backward()
            g = {n: p.grad for n, p in wm.named_parameters() if p.grad is not None}
            assert g.keys() == g_ref.keys()
            for n in g:  # float32 sums in another order: compare relative to the gradient's size
                err = float((g[n] - g_ref[n]).norm() / g_ref[n].norm().clamp(min=1e-12))
                assert err < 1e-5, (rope, ck, n, err)
        wm.grad_checkpoint = False
        with torch.no_grad():
            with FlopCounterMode(display=False) as full:
                recompute(wm, ctx, steps, c, noise)
            with FlopCounterMode(display=False) as cached:
                wm.rollout_cached(ctx, steps, c, noise)
        frames_full = sum(range(4, 4 + steps))  # 4 + 5 + ... frame-passes
        assert cached.get_total_flops() < 1.2 * (4 + steps - 1) / frames_full * full.get_total_flops()


def test_world_model_loss_is_unchanged_by_the_cached_rollout():
    import torch.nn.functional as F

    import cocogoat.tasks.task2_world as t2

    torch.manual_seed(0)
    cfg = t2.Task2Config()
    cfg.amp, cfg.rollout_fraction = False, 0.5
    wm = WorldModel(WorldModelConfig(latent_channels=4, latent_size=4, patch=2, dim=32, depth=2, heads=2,
                                     max_frames=cfg.clip_len - 1))
    with torch.no_grad():
        for p in wm.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    z = torch.randn(4, cfg.clip_len, 4, 4, 4)
    z_in = z + 0.05 * torch.randn_like(z)
    loss, stats = t2.world_model_loss(cfg, wm, z, z_in, torch.device("cpu"))
    # the loss as it was computed before the cache: k forwards over the growing sequence
    k, br = cfg.rollout_k, 2
    seq, preds = z_in[:br, :cfg.clip_len - k], []
    for _ in range(k):
        preds.append(wm(seq)[:, -1:])
        seq = torch.cat([seq, preds[-1]], dim=1)
    ro = F.mse_loss(torch.cat(preds, 1), z[:br, cfg.clip_len - k:])
    tf = F.mse_loss(wm(z_in[:, :-1]), z[:, 1:])
    assert abs(float(loss) - float(tf + cfg.rollout_weight * ro)) < 1e-5
    assert abs(stats["rollout_mse"] - float(ro)) < 1e-6


def test_task5_trains_every_output_that_a_generated_video_uses():
    """generate() starts a video from ONE frame, so its first predictions come from outputs 0..ctx-2. The
    self-forcing rollout loss (from ctx real frames) never reaches those outputs; the context term does."""
    from cocogoat.tasks.task5_world_gan import context_mse

    torch.manual_seed(0)
    ctx, roll = 4, 4
    wm = WorldModel(WorldModelConfig(latent_channels=4, latent_size=4, patch=2, dim=32, depth=2, heads=2,
                                     max_frames=ctx + roll - 1))
    with torch.no_grad():
        for p in wm.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    z = torch.randn(2, ctx + roll, 4, 4, 4)

    preds, ctx_preds = wm.rollout_cached(z[:, :ctx], roll, return_context=True)
    assert torch.allclose(ctx_preds, wm(z[:, :ctx])[:, :-1], atol=1e-5)  # the teacher-forced predictions
    assert torch.allclose(preds, wm.rollout_cached(z[:, :ctx], roll), atol=1e-6)

    # a probe added to every output position tells which outputs a loss supervises
    probe = torch.zeros(2, ctx + roll - 1, 4, 4, 4, requires_grad=True)
    plain = wm.forward_cached

    def probed(z_new, state=None, *a, **k):
        t0 = 0 if state is None else state["t"]
        out, st = plain(z_new, state, *a, **k)
        return out + probe[:, t0:t0 + out.shape[1]], st

    wm.forward_cached = probed
    preds, ctx_preds = wm.rollout_cached(z[:, :ctx], roll, return_context=True)
    extra = {"preds": preds, "target": z[:, ctx:], "ctx_preds": ctx_preds, "ctx_target": z[:, 1:ctx]}
    roll_mse = (extra["preds"] - extra["target"]).square().mean()
    g_old = torch.autograd.grad(roll_mse, probe, retain_graph=True)[0].flatten(2).norm(dim=2).sum(0)
    g_new = torch.autograd.grad(roll_mse + context_mse(extra), probe)[0].flatten(2).norm(dim=2).sum(0)
    assert (g_old[:ctx - 1] == 0).all() and (g_old[ctx - 1:] > 0).all()  # outputs 0..ctx-2: no signal before
    assert (g_new > 0).all()                                                # every output position now
    # one real frame of context: nothing to add
    one = {"preds": preds, "ctx_preds": ctx_preds[:, :0], "ctx_target": z[:, 1:1]}
    assert float(context_mse(one)) == 0.0


def test_latent_clip_bank_gives_the_latents_of_encoding_each_sampled_clip():
    """Task 5's pre-encoded bank must reproduce ClipBank.sample_clips + encode: same clips, same flips (the
    encoder's own mirror image, not a flipped latent grid), up to float16 storage."""
    from cocogoat.data.video import LatentClipBank
    from cocogoat.tasks.task5_world_gan import _Rows

    torch.manual_seed(0)
    vae = VAE(VAEConfig(channels=(8, 16), blocks=(1, 1), mid_blocks=1, latent_channels=4, heads=2)).eval()
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (60, 16, 16, 3), dtype=np.uint8)
    seg = np.repeat(np.arange(4), 15)
    keep = np.flatnonzero(seg != 1)  # a non-contiguous subset, read row by row as from a memory map
    enc = vae.encode_normalized
    pix = ClipBank(frames[keep], seg[keep], "cpu")
    lat = LatentClipBank(_Rows(frames, keep), seg[keep], enc, "cpu", chunk=7)
    assert len(lat) == len(pix) == 45 and lat.z.dtype == torch.float16 and lat.z.shape[1] == 2
    torch.manual_seed(1)
    x = pix.sample_clips(6, 5)
    with torch.no_grad():
        want = enc(x.flatten(0, 1)).view(6, 5, *lat.z.shape[2:])
    torch.manual_seed(1)
    z, segs = lat.sample_clips(6, 5)
    assert z.dtype == torch.float32 and z.shape == want.shape
    assert (z - want).abs().max() <= 1e-3 * want.abs().max()
    # the flips were real: flipped clips differ from the unflipped latents of the same frames
    torch.manual_seed(1)
    starts = pix.valid_starts(5)
    pick = starts[torch.randint(len(starts), (6,))]
    flip = torch.rand(6) < 0.5
    assert flip.any() and (~flip).any()
    idx = pick[:, None] + torch.arange(5)[None]
    assert torch.equal(z, lat.z[idx, flip.long()[:, None]].float())
    assert torch.equal(segs, pix.seg[pick])
    assert not torch.allclose(lat.z[:, 0].float(), lat.z[:, 1].float().flip(-1), atol=1e-2)  # not a grid flip
    nf = LatentClipBank(_Rows(frames, keep), seg[keep], enc, "cpu", xflip=False)
    assert nf.z.shape[1] == 1 and nf.sample_clips(2, 5, xflip=False)[0].shape == (2, 5, *lat.z.shape[2:])


def test_task5_smoke_run_goes_end_to_end(tmp_path, monkeypatch):
    """Offline Task 5 on tiny synthetic clips: data -> VAE -> world GAN (pre-encoded latents, KV-cached rollouts,
    context loss) -> SR -> final evaluation with videos.

    Also: every VAE pass without gradients in the world-GAN stage (latent bank, evaluation, sample grids) goes
    through the pixel-count split of encode_normalized / decode_normalized (test_bulk_vae_passes_are_sized_by_pixels),
    here shrunk to 2 frames per pass. Its evaluation encodes 256 held-out clips x 12 frames: one pass of 3072
    frames at 256 px would need ~340 GiB; split into passes of 32 frames it peaks at ~3.6 GiB.

    The VAE stage trains on half-side crops, as the full run does (128 of 256 px; here 32 of 64)."""
    import json

    import cocogoat.models.vae as vae_mod
    import cocogoat.tasks.task2_world as t2
    import cocogoat.tasks.task5_world_gan as t5
    from cocogoat.data.inter4k import make_fake_clips
    from cocogoat.models.vae import VAE

    monkeypatch.setattr(t5, "LOCAL_CACHE", tmp_path / "cache")  # the decoded-clip cache is keyed by clip count
    seen = {"on": False, "max": 0, "calls": 0}
    for name in ("encode", "decode"):  # the passes themselves, below encode_normalized / decode_normalized
        def wrapped(self, x, *a, _orig=getattr(VAE, name), **k):
            if seen["on"] and not torch.is_grad_enabled():
                seen["max"], seen["calls"] = max(seen["max"], x.shape[0]), seen["calls"] + 1
            return _orig(self, x, *a, **k)
        monkeypatch.setattr(VAE, name, wrapped)
    train_worldgan = t5.train_worldgan

    def watched(*a, **k):
        seen["on"] = True
        try:
            with monkeypatch.context() as m:
                m.setattr(vae_mod, "BULK_PIXELS", 2 * 64 * 64)  # 2 frames per pass at the smoke run's 64 px
                return train_worldgan(*a, **k)
        finally:
            seen["on"] = False

    monkeypatch.setattr(t5, "train_worldgan", watched)
    crops, random_crops = [], t2.random_crops

    def recording_crops(x, size):
        crops.append((x.shape[-1], size))
        return random_crops(x, size)

    monkeypatch.setattr(t2, "random_crops", recording_crops)
    make_fake_clips(tmp_path / "clips", n=4, frames=60, size=(160, 96))
    run = tmp_path / "run"
    args = ["--smoke", "--local_clips", str(tmp_path / "clips"), "--run_dir", str(run), "--device", "cpu"]
    t5.main(args)
    assert seen["calls"] > 0 and seen["max"] <= 2, seen
    assert crops and set(crops) == {(64, 32)}, crops  # every VAE training batch: 32 px crops of 64 px frames

    def sr_vals(sub):  # the SR validation also scores inputs from the VAE round trip (a diagnostic)
        rows = [json.loads(line) for line in (run / sub / "metrics.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r.get("kind") == "sr_val"]
        assert rows and all(math.isfinite(r["lpips_sr_mapped"]) and math.isfinite(r["psnr_bicubic_mapped"])
                            for r in rows)
        return rows

    sr_vals("sr")
    # a second SR arm in the same folder (an A/B of sr_mapped_prob): its own sr_<tag>/ and eval_<tag>/, sharing
    # the VAE and world GAN, and leaving the first arm as it was
    first_sr = (run / "sr" / "sr.pt").read_bytes()
    arm = ["--override", '{"sr_mapped_prob": 0.5, "sr_tag": "mapped"}']
    t5.main(args + ["--stage", "sr"] + arm)
    t5.main(args + ["--stage", "eval"] + arm)
    sr_vals("sr_mapped")
    assert (run / "sr" / "sr.pt").read_bytes() == first_sr
    assert math.isfinite(json.loads((run / "eval_mapped" / "final_metrics.json").read_text())["image_fid_1024"])
    rows = [json.loads(line) for line in (run / "worldgan" / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if r.get("kind") == "train"]
    assert train and all(r["wm_mse_ctx"] > 0 and math.isfinite(r["wm_mse"]) for r in train)
    evals = [r for r in rows if r.get("kind") == "eval" and "wm_latent_mse" in r]
    keys = ("zero_latent_mse", "shrunk_copy_latent_mse", "wm_latent_energy")  # test_task5_latent_baselines_...
    assert evals and all(len(r[k]) == len(r["wm_latent_mse"]) and all(map(math.isfinite, r[k]))
                         for r in evals for k in keys)
    assert (run / "worldgan" / "world_gan.pt").exists()
    # by default the world GAN fine-tunes the decoder (the user's decision, 2 January 2027): tests/test_task5_decoder_ft
    assert json.loads((run / "worldgan" / "DONE").read_text())["decoder_fine_tuned"] is True
    assert "decoder" in torch.load(run / "worldgan" / "world_gan.pt", map_location="cpu", weights_only=False)
    rec = [r for r in rows if r.get("kind") == "eval" and "rec_psnr" in r]
    assert rec and all(math.isfinite(r["rec_fid"]) and math.isfinite(r["rec_psnr"]) for r in rec)
    assert "fine-tuned decoder" in (run / "eval" / "report.md").read_text()
    final = json.loads((run / "eval" / "final_metrics.json").read_text())
    assert math.isfinite(final["image_fid_1024"]) and "video_mean_abs_frame_diff_256" in final
    assert math.isfinite(final["image_fd_clip_1024"]) and final["image_fd_clip_1024"] > 0
    assert list((run / "eval" / "videos").glob("*.mp4"))


def test_task5_row_view_fills_the_sr_bank_chunk_by_chunk():
    """Task 5's SR stage took hr[hr_train]: a full host copy of the training frames (25 GiB at 1024 px for the
    full dataset) before to_device_nchw copied them to the GPU in chunks. A lazy row view keeps the same frames
    (and leaves out the unwritten -1 slots, which a plain prefix slice would keep) and reads one chunk at a time."""
    from cocogoat.data.images import to_device_nchw
    from cocogoat.tasks.task5_world_gan import _Rows

    class Recorder:  # stands in for the memory map: records how many rows each read takes
        def __init__(self, a):
            self.a, self.reads = a, []

        @property
        def shape(self):
            return self.a.shape

        def __getitem__(self, k):
            self.reads.append(len(np.atleast_1d(k)))
            return self.a[k]

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (40, 6, 6, 3), dtype=np.uint8)
    idx = np.array([i for i in range(36) if i % 9 != 8])  # training rows; one unwritten slot per clip left out
    rec = Recorder(arr)
    view = _Rows(rec, idx)
    assert view.shape == (len(idx), 6, 6, 3) and isinstance(view[2:5], _Rows)
    n_val = 3
    got = to_device_nchw(view[:-n_val], "cpu", chunk=4)
    assert torch.equal(got, to_device_nchw(arr[idx][:-n_val], "cpu", chunk=4))
    assert rec.reads and max(rec.reads) <= 4, rec.reads  # never the whole set at once
    assert np.array_equal(np.asarray(view[-n_val:]), arr[idx[-n_val:]])
    assert np.array_equal(view[np.array([0, 5])], arr[idx[[0, 5]]]) and np.array_equal(view[1], arr[idx[1]])


def test_vae_crop_training_feeds_crops_to_the_vae_and_its_critic(tmp_path, monkeypatch):
    """Task2Config.vae_crop: the VAE trains on random crops and its critic is built at the crop size; evaluation,
    the sample grids and the latent statistics still see whole frames (under no_grad, so not recorded here)."""
    import cocogoat.tasks.task2_world as t2
    from cocogoat.models.gan2d import Discriminator
    from cocogoat.models.vae import VAE

    seen = {"vae": set(), "D": set()}
    vae_fwd, d_fwd = VAE.forward, Discriminator.forward

    def vae_rec(self, x, *a, **k):
        if torch.is_grad_enabled():
            seen["vae"].add(tuple(x.shape[-2:]))
        return vae_fwd(self, x, *a, **k)

    def d_rec(self, x, *a, **k):
        seen["D"].add(tuple(x.shape[-2:]))
        return d_fwd(self, x, *a, **k)

    monkeypatch.setattr(VAE, "forward", vae_rec)
    monkeypatch.setattr(Discriminator, "forward", d_rec)
    cfg = t2.smoke_config(t2.Task2Config())
    cfg.run_root, cfg.dataset, cfg.device, cfg.stage = str(tmp_path), "mmnist", "cpu", "vae"
    cfg.vae_crop = 32
    t2.run(cfg)
    assert seen["vae"] == {(32, 32)} and seen["D"] == {(32, 32)}, seen
    assert list(tmp_path.rglob("vae.pt"))  # the stage finished and saved the VAE


def test_task5_sliding_rollout_keeps_each_frames_noise_like_the_cached_training_rollout():
    """Training rolls out with the key/value cache: each frame's noise tokens are drawn once and kept. Evaluation
    and generation slide a max_frames window and re-run the model on it; they must give every frame the same
    noise in every window it appears in (the training semantics), not a fresh draw per step."""
    import cocogoat.tasks.task5_world_gan as t5

    torch.manual_seed(0)
    wm = WorldModel(WorldModelConfig(latent_channels=4, latent_size=4, patch=2, dim=32, depth=2, heads=2,
                                     max_frames=7, cond_dim=8, noise_dim=4))
    with torch.no_grad():  # off the zero-initialised head and gates
        for p in wm.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    wm.eval()
    ctx, c = torch.randn(2, 4, 4, 4, 4), torch.randn(2, 8)
    with torch.no_grad():
        torch.manual_seed(1)
        noise = torch.randn(2, 4 + 3 - 1, wm.n_tokens, 4)
        ref = wm.rollout_cached(ctx, 3, c, noise)
        out = t5.slide_rollout(wm, ctx, 3, c, noise=noise)  # fits the window: must equal the cached rollout
    assert torch.allclose(out, ref, atol=1e-5), float((out - ref).abs().max())

    calls = []  # past the window: record which noise each frame gets in each call
    fwd = wm.forward
    wm.forward = lambda z, cond=None, noise=None, **k: (calls.append(noise), fwd(z, cond, noise=noise, **k))[1]
    with torch.no_grad():
        t5.slide_rollout(wm, ctx, 10, c)
    starts = [max(0, 4 + k - 7) for k in range(10)]  # step k: the window ends at frame 4 + k - 1
    assert len(calls) == len(starts)
    seen = {}
    for s, nz in zip(starts, calls):
        assert nz is not None
        for j in range(nz.shape[1]):
            frame = s + j
            if frame in seen:
                assert torch.equal(seen[frame], nz[:, j]), f"frame {frame} got a new noise draw"
            seen[frame] = nz[:, j]
    assert max(starts) > 0 and len(seen) == 4 + 10 - 1


def test_sr_resize_up_sampling_costs_the_same_flops_and_has_no_sub_pixel_pattern():
    from torch.utils.flop_counter import FlopCounterMode

    from cocogoat.models.sr import SRConfig, SRNet

    small = dict(channels=16, blocks=1, hr_channels=8, hr_blocks=1)
    torch.manual_seed(0)
    lr = torch.rand(2, 3, 8, 8) * 2 - 1
    flops, params = {}, {}
    for up in ("subpixel", "resize"):
        net = SRNet(SRConfig(**small, up=up))
        bic = torch.nn.functional.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False)
        assert torch.allclose(net(lr), bic)  # zero-initialised output: starts as bicubic in both modes
        with FlopCounterMode(display=False) as fc:
            net(lr)
        flops[up] = fc.get_total_flops()
        params[up] = sum(p.numel() for m in net.ups for p in m.parameters())
    assert flops["resize"] == flops["subpixel"]
    assert params["resize"] < params["subpixel"] / 3  # a quarter of the up-sampling weights (plus biases)
    torch.manual_seed(0)
    net = SRNet(SRConfig(**small, up="resize"))
    h = torch.ones(1, 16, 6, 6) * torch.randn(1, 16, 1, 1)  # spatially constant features
    inner = (slice(None), slice(None), slice(2, -2), slice(2, -2))  # away from the zero-padded borders
    y = torch.nn.functional.interpolate(h, scale_factor=2, mode="nearest")
    assert net.ups[0](y)[inner].std(dim=(2, 3)).max() < 1e-5  # constant in, constant out
    sub = SRNet(SRConfig(**small))
    z = torch.nn.functional.pixel_shuffle(sub.ups[0](h), 2)
    assert z[inner].std(dim=(2, 3)).max() > 1e-2  # sub-pixel weights: a 2x2-periodic output
    assert SRConfig().up == "subpixel"  # SR configs saved before the option existed load unchanged


def test_sr_paired_crops_align_low_res_with_high_res():
    """SR training on mapped inputs (Task 5: the VAE round trip of each frame) crops the high-res frame and the
    matching low-res image together: offsets on the scale grid, so the low-res crop covers the same pixels."""
    import torch.nn.functional as F

    from cocogoat.tasks.task4_hires import paired_crops

    torch.manual_seed(0)
    lo = torch.randint(0, 256, (5, 3, 8, 6), dtype=torch.uint8)
    hr = lo.repeat_interleave(4, 2).repeat_interleave(4, 3)  # constant 4x4 blocks: lo is hr's exact 4x pooling
    for _ in range(3):
        hr_c, lr_c = paired_crops(hr, lo, 7, 16, 4)
        assert hr_c.shape == (7, 3, 16, 16) and lr_c.shape == (7, 3, 4, 4)
        assert hr_c.min() >= -1 and hr_c.max() <= 1  # floats in [-1, 1], like crops()
        assert torch.equal(lr_c, hr_c[:, :, ::4, ::4])  # off the grid, a crop would start inside a block
        assert torch.allclose(F.avg_pool2d(hr_c, 4), lr_c, atol=1e-6)


def _tiny_sr_setup(tmp_path, monkeypatch):
    """A tiny SR stage (8 -> 32 px, whole-frame crops) whose training inputs are recorded (forward calls with grad)."""
    import cocogoat.tasks.task4_hires as t4
    from cocogoat.models import sr as sr_mod

    cfg = t4.smoke_config(t4.Task4Config(run_dir=str(tmp_path)))
    cfg.low_res, cfg.hr_res, cfg.sr_batch = 8, 32, 3
    cfg.sr_hours = 100.0  # schedule progress stays ~0: no adversarial phase, so only the data draws use the RNG
    rng = np.random.default_rng(0)
    hr = rng.integers(0, 256, (12, 32, 32, 3), dtype=np.uint8)
    rec = {"inputs": [], "stop_at": None}
    fwd = sr_mod.SRNet.forward

    class Stop(Exception):
        pass

    def forward(self, x):
        if torch.is_grad_enabled():
            rec["inputs"].append(x.detach().clone())
            if rec["stop_at"] and len(rec["inputs"]) == rec["stop_at"]:
                raise Stop  # an interrupted session: the checkpoint of the previous step is on disk
        return fwd(self, x)

    monkeypatch.setattr(sr_mod.SRNet, "forward", forward)
    return t4, cfg, hr, rec, Stop


def test_sr_training_continues_its_random_stream_after_a_resume(tmp_path, monkeypatch):
    """train_sr restores the checkpoint's RNG state; drawing the fixed validation crops must not then reset it
    (torch.manual_seed(123) did, so every resumed session replayed the batches of the first session's steps)."""
    import pytest

    t4, cfg, hr, rec, Stop = _tiny_sr_setup(tmp_path, monkeypatch)
    cfg.max_steps = 6
    torch.manual_seed(0)
    t4.train_sr(cfg, hr, torch.device("cpu"), tmp_path / "a")  # one session, steps 1..6
    full = rec["inputs"]
    rec["inputs"], rec["stop_at"] = [], 4
    torch.manual_seed(0)
    with pytest.raises(Stop):  # the session stops in step 4; steps 1..3 are checkpointed
        t4.train_sr(cfg, hr, torch.device("cpu"), tmp_path / "b")
    assert all(torch.equal(a, b) for a, b in zip(rec["inputs"][:3], full[:3]))
    rec["inputs"], rec["stop_at"] = [], None
    torch.manual_seed(1)  # a new session starts from another global state; the checkpoint restores the stream
    t4.train_sr(cfg, hr, torch.device("cpu"), tmp_path / "b")  # resumes at step 3: steps 4..6
    assert len(rec["inputs"]) == 3
    assert all(torch.equal(a, b) for a, b in zip(rec["inputs"], full[3:])), "the resumed batches differ"


def test_task5_world_gan_resume_continues_the_random_stream(tmp_path, monkeypatch):
    """A Colab disconnect in the middle of the world-GAN stage: the next session resumes from the last checkpoint and
    draws the batches an uninterrupted run would have drawn. Its FD reference frames come from their own seed, so
    every session scores against the same frames; they used to be drawn from the training stream at each session's
    first evaluation, which also shifted the batches after a resume."""
    import dataclasses

    import pytest

    import cocogoat.tasks.task5_world_gan as t5
    from cocogoat.data.video import LatentClipBank
    from cocogoat.models.vae import VAE

    cfg = t5.smoke_config(t5.Task5Config())
    cfg.max_steps, cfg.gan_hours = 6, 100.0  # schedule progress stays ~0; evaluation and checkpoints every step
    torch.manual_seed(0)
    vae_path = tmp_path / "vae.pt"
    torch.save({"vae": VAE(cfg.vae_stage.vae).state_dict(), "vae_config": dataclasses.asdict(cfg.vae_stage.vae)},
               vae_path)
    rng = np.random.default_rng(0)
    low = rng.integers(0, 256, (6 * 12, 64, 64, 3), dtype=np.uint8)  # 6 clips of 12 frames, the last one held out
    seg = np.repeat(np.arange(6), 12)
    emb = rng.normal(size=(6, 768)).astype(np.float32)
    rec = {"batches": [], "stop_at": None}
    sample = LatentClipBank.sample_clips

    class Stop(Exception):
        pass

    def recording(self, *a, **k):  # two draws per step: the critics' batch and the generators' batch
        out = sample(self, *a, **k)
        rec["batches"].append(out[0].clone())
        if rec["stop_at"] and len(rec["batches"]) == rec["stop_at"]:
            raise Stop  # an interrupted session: steps 1..3 are checkpointed
        return out

    monkeypatch.setattr(LatentClipBank, "sample_clips", recording)
    cpu = torch.device("cpu")
    torch.manual_seed(0)
    t5.train_worldgan(cfg, vae_path, low, seg, emb, cpu, tmp_path / "a")  # one session, steps 1..6
    full = rec["batches"]
    assert len(full) == 12
    rec["batches"], rec["stop_at"] = [], 7  # stops at the first draw of step 4
    torch.manual_seed(0)
    with pytest.raises(Stop):
        t5.train_worldgan(cfg, vae_path, low, seg, emb, cpu, tmp_path / "b")
    assert all(torch.equal(a, b) for a, b in zip(rec["batches"], full[:7]))
    rec["batches"], rec["stop_at"] = [], None
    torch.manual_seed(1)  # a new session starts from another global state; the checkpoint restores the stream
    t5.train_worldgan(cfg, vae_path, low, seg, emb, cpu, tmp_path / "b")  # resumes at step 3: steps 4..6
    assert len(rec["batches"]) == 6
    assert all(torch.equal(a, b) for a, b in zip(rec["batches"], full[6:])), "the resumed batches differ"
    # weights, optimisers and EMA come back too: the final generators match the uninterrupted run's (the time-based
    # schedules differ by ~1e-10 relative between the two runs, hence a tolerance)
    final_a, final_b = (torch.load(tmp_path / r / "world_gan.pt", weights_only=False) for r in "ab")
    for k in ("E_img", "E_wm"):
        for name, v in final_a[k].items():
            assert torch.allclose(v.float(), final_b[k][name].float(), rtol=1e-5, atol=1e-7), (k, name)


def test_cap_scales_only_the_critics_gradient_into_the_world_model():
    """wm_adv_cap: the gradient that reaches the world model from the critics (through the GradScale view of its
    predictions) is scaled to cap x the MSE gradient's norm when larger, never up; the MSE gradient is untouched."""
    from cocogoat.tasks.task5_world_gan import GradScale, cap_adversarial_scale

    torch.manual_seed(0)
    x, target = torch.randn(8, 4), torch.randn(8, 3)
    for k, cap in ((50.0, 1.0), (50.0, 0.5), (1e-3, 1.0)):  # critics' gradient large, large, tiny
        W = torch.randn(4, 3, requires_grad=True)
        holder = {"s": 1.0}
        preds = x @ W
        preds_adv = GradScale.apply(preds, holder)
        adv = k * preds_adv.sum()
        mse = (preds - target).square().mean()
        s = cap_adversarial_scale(adv, preds_adv, mse, preds, cap, holder)
        d_mse = (2 * (preds - target) / preds.numel()).detach()
        expect = min(1.0, cap * float(d_mse.norm()) / float(torch.full_like(preds, k).norm()))
        assert abs(s - expect) < 1e-6 * max(1.0, expect), (k, cap, s, expect)
        (adv + mse).backward()
        assert torch.allclose(W.grad, x.T @ (d_mse + s * k), atol=1e-6), (k, cap)
        if k == 1e-3:
            assert s == 1.0  # a small critic gradient is left as it is


def test_task5_world_gan_applies_the_adversarial_cap(tmp_path, monkeypatch):
    """With wm_adv_cap set, the stage scales the critics' gradient into the world model (logged wm_adv_scale). With
    a vanishing cap the world model's first gradient equals its gradient without any critic term: both critics'
    paths (D_lat's predicted frames, D_T's windows) go through the scaling; the image generator's do not."""
    import dataclasses
    import json

    import cocogoat.tasks.task5_world_gan as t5
    from cocogoat.models.latent_gan import LatentGenerator
    from cocogoat.models.vae import VAE
    from cocogoat.train.adversarial import AdversarialTrainer

    torch.manual_seed(0)
    cfg0 = t5.smoke_config(t5.Task5Config())
    vae_path = tmp_path / "vae.pt"
    torch.save({"vae": VAE(cfg0.vae_stage.vae).state_dict(), "vae_config": dataclasses.asdict(cfg0.vae_stage.vae)},
               vae_path)
    rng = np.random.default_rng(0)
    low = rng.integers(0, 256, (6 * 12, 64, 64, 3), dtype=np.uint8)
    seg = np.repeat(np.arange(6), 12)
    emb = rng.normal(size=(6, 768)).astype(np.float32)
    clip, grads = torch.nn.utils.clip_grad_norm_, []

    def recording_clip(params, *a, **k):  # the generator step's gradients, right after its backward pass
        params = list(params)
        grads.append([q.grad.clone() if q.grad is not None else torch.zeros_like(q) for q in params])
        return clip(params, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)

    def run(name, steps, cap, mse_weight=None):
        cfg = t5.smoke_config(t5.Task5Config())
        cfg.max_steps, cfg.gan_hours, cfg.wm_adv_cap = steps, 100.0, cap
        cfg.mse_weight = mse_weight or cfg.mse_weight
        torch.manual_seed(0)
        t5.train_worldgan(cfg, vae_path, low, seg, emb, torch.device("cpu"), tmp_path / name)
        return cfg

    refs, cap_fn = [], t5.cap_adversarial_scale

    def recording_cap(adv, preds_adv, mse, preds, cap, holder):  # the reference the stage passes
        refs.append(float(mse))
        return cap_fn(adv, preds_adv, mse, preds, cap, holder)

    monkeypatch.setattr(t5, "cap_adversarial_scale", recording_cap)
    cfg = run("capped", 2, 1e-3, mse_weight=(0.5, 0.5))
    rows = [json.loads(line) for line in open(tmp_path / "capped" / "metrics.jsonl")]
    train_rows = [r for r in rows if r.get("kind") == "train"]
    scales = [r["wm_adv_scale"] for r in train_rows]
    assert len(scales) == 2 and all(0.0 < v < 1.0 for v in scales), scales
    # the reference is the MSE anchor as weighted in the loss (mse_weight x rollout MSE), not the bare MSE
    assert all(abs(r["mse_w"] - 0.5) < 1e-9 for r in train_rows)
    for r, ref in zip(train_rows, refs):
        assert abs(ref - r["mse_w"] * r["wm_mse"]) < 1e-5 * max(1.0, ref), (ref, r["mse_w"], r["wm_mse"])
    n_img = len(list(LatentGenerator(cfg.G_img).parameters()))  # opt_G clips G_img's parameters, then G_wm's
    grads.clear()
    run("vanishing", 1, 1e-12)
    capped = grads[0][n_img:]
    grads.clear()
    run("uncapped", 1, 0.0)
    uncapped = grads[0][n_img:]
    g_adv = AdversarialTrainer.g_adversarial_loss
    monkeypatch.setattr(AdversarialTrainer, "g_adversarial_loss",
                        lambda self, *a, **k: (lambda out: (0.0 * out[0], out[1]))(g_adv(self, *a, **k)))
    grads.clear()
    run("no_critics", 1, 0.0)
    plain = grads[0][n_img:]
    assert any(g.abs().sum() > 0 for g in plain)
    assert not all(torch.allclose(a, b, rtol=1e-4, atol=1e-9) for a, b in zip(uncapped, plain)), \
        "without the cap the critics' gradient should reach the world model"
    for a, b in zip(capped, plain):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-9), "a critic's gradient reaches the world model unscaled"


def test_task5_score_anchor_scores_several_rollouts_per_context(tmp_path, monkeypatch):
    """wm_score (postmortem E5b: with an MSE anchor the world model fades; a proper scoring rule over several
    rollouts per context did not, on the CPU bench). The default anchor stays the MSE and calls no scoring rule.
    With "mscrps" the generator step rolls out wm_samples copies of each context (same inputs, other model noise)
    and the anchor is the multi-scale CRPS of the rollout plus that of the context's predictions, over every power
    of two up to the latent grid; the logged wm_score is that anchor, and wm_adv_cap's reference is the rollout
    term as weighted in the loss. Bad values are refused."""
    import dataclasses
    import json

    import pytest

    import cocogoat.tasks.task5_world_gan as t5
    from cocogoat.losses import haar_crps, multiscale_crps
    from cocogoat.models.vae import VAE

    assert (t5.Task5Config().wm_score, t5.Task5Config().wm_samples) == ("mse", 2)
    torch.manual_seed(0)
    cfg0 = t5.smoke_config(t5.Task5Config())
    vae_path = tmp_path / "vae.pt"
    torch.save({"vae": VAE(cfg0.vae_stage.vae).state_dict(), "vae_config": dataclasses.asdict(cfg0.vae_stage.vae)},
               vae_path)
    rng = np.random.default_rng(0)
    low = rng.integers(0, 256, (6 * 12, 64, 64, 3), dtype=np.uint8)
    seg = np.repeat(np.arange(6), 12)
    emb = rng.normal(size=(6, 768)).astype(np.float32)
    cpu = torch.device("cpu")

    def run(name, steps, **kw):
        cfg = t5.smoke_config(t5.Task5Config())
        cfg.max_steps, cfg.gan_hours = steps, 100.0
        for k, v in kw.items():
            setattr(cfg, k, v)
        torch.manual_seed(0)
        t5.train_worldgan(cfg, vae_path, low, seg, emb, cpu, tmp_path / name)
        return cfg, [r for r in map(json.loads, open(tmp_path / name / "metrics.jsonl")) if r.get("kind") == "train"]

    def refuse(*a, **k):
        raise AssertionError("the MSE anchor must not call a scoring rule")

    for f in ("multiscale_crps", "energy_score", "haar_crps"):
        monkeypatch.setattr(t5, f, refuse)
    _, rows = run("mse", 1)
    assert "wm_score" not in rows[0]
    calls, refs, cap_fn = [], [], t5.cap_adversarial_scale

    def recording(samples, target, scales=(1, 2, 4, 8), alpha=1.0):
        out = multiscale_crps(samples, target, scales, alpha)
        calls.append((tuple(samples.shape), tuple(target.shape), tuple(scales), float(out)))
        return out

    def recording_cap(adv, preds_adv, mse, preds, cap, holder):
        refs.append(float(mse))
        return cap_fn(adv, preds_adv, mse, preds, cap, holder)

    monkeypatch.setattr(t5, "multiscale_crps", recording)
    monkeypatch.setattr(t5, "cap_adversarial_scale", recording_cap)
    cfg, rows = run("ms", 2, wm_score="mscrps", wm_adv_cap=1.0)
    b, roll, ctx, lc, ls = cfg.batch, cfg.roll, cfg.ctx, cfg.wm.latent_channels, cfg.wm.latent_size
    scales = tuple(2 ** i for i in range(ls.bit_length()) if ls % 2 ** i == 0)
    assert scales[-1] == ls and len(rows) == 2 and len(calls) == 4  # generator steps only: rollout, then context
    for step in range(2):
        (s1, t1, k1, v1), (s2, t2, k2, v2) = calls[2 * step], calls[2 * step + 1]
        assert (s1, t1, k1) == ((2, b, roll, lc, ls, ls), (b, roll, lc, ls, ls), scales)
        assert (s2, t2, k2) == ((2, b, ctx - 1, lc, ls, ls), (b, ctx - 1, lc, ls, ls), scales)
        assert abs(rows[step]["wm_score"] - (v1 + v2)) < 1e-5 * max(1.0, v1 + v2)
        assert abs(refs[step] - rows[step]["mse_w"] * v1) < 1e-5 * max(1.0, refs[step])
        assert 0.0 < rows[step]["wm_adv_scale"] <= 1.0
    for i, kw in enumerate(({"wm_score": "l1"}, {"wm_score": "mscrps", "wm_samples": 1})):
        with pytest.raises(ValueError):
            run(f"bad{i}", 1, **kw)
    monkeypatch.setattr(t5, "haar_crps", haar_crps)  # the suggested value (postmortem E5c) runs the stage too
    _, rows = run("haar", 1, wm_score="haar")
    assert np.isfinite(rows[0]["wm_score"]) and rows[0]["wm_score"] > 0


def test_task5_score_anchor_each_kind_calls_its_scoring_rule():
    """score_anchor for every non-MSE wm_score (the stage test above runs "mscrps" end to end): "energy" scores each
    latent frame as one event; "mscrps" and "haar" pool by every power of two dividing the latent grid (for a
    non-square grid, the gcd of its sides), up to Task 5's 32 x 32; a one-frame context (no teacher-forced
    predictions) scores 0."""
    import cocogoat.tasks.task5_world_gan as t5
    from cocogoat.losses import energy_score, haar_crps, multiscale_crps

    assert t5.score_scales(8) == (1, 2, 4, 8) and t5.score_scales(12) == (1, 2, 4)
    assert t5.score_scales(32) == (1, 2, 4, 8, 16, 32)
    g = torch.Generator().manual_seed(0)
    s = torch.randn(2, 3, 2, 4, 8, 16, generator=g)  # (m, B, T, C, h, w): gcd(8, 16) = 8 -> scales 1, 2, 4, 8
    t = torch.randn(3, 2, 4, 8, 16, generator=g)
    assert torch.equal(t5.score_anchor("energy", s, t), energy_score(s, t, 3))
    assert torch.equal(t5.score_anchor("mscrps", s, t), multiscale_crps(s, t, (1, 2, 4, 8)))
    assert torch.equal(t5.score_anchor("haar", s, t), haar_crps(s, t, (1, 2, 4, 8)))
    s32, t32 = torch.randn(2, 1, 1, 2, 32, 32, generator=g), torch.randn(1, 1, 2, 32, 32, generator=g)
    assert torch.equal(t5.score_anchor("haar", s32, t32), haar_crps(s32, t32, (1, 2, 4, 8, 16, 32)))
    for kind in ("energy", "mscrps", "haar"):
        assert torch.isfinite(t5.score_anchor(kind, s32, t32))
        zero = t5.score_anchor(kind, s[:, :, :0], t[:, :0])
        assert zero.shape == () and zero.item() == 0.0


def test_task5_world_model_lr_multiplier_scales_only_the_world_models_updates(tmp_path, monkeypatch):
    """wm_lr_mult (postmortem E6, D4: on the CPU bench the world model learned the motion only at 5x the stage's
    lr, and generalised at that rate with 4x the training clips). The default keeps opt_G's single group, as
    before (a resumed run finds the optimizer it saved), and logs no wm_lr. With wm_lr_mult = 3 the world model's
    parameters get their own group at 3x the stage's lr at every step (logged wm_lr); the image generator keeps the
    stage's lr. From the same start, the first update (Adam with beta1 = 0: lr x g / (|g| + eps), the same
    gradients in both runs) leaves the image generator's change as it is and triples the world model's."""
    import dataclasses
    import json

    import pytest

    import cocogoat.tasks.task5_world_gan as t5
    from cocogoat.models.latent_gan import LatentGenerator
    from cocogoat.models.vae import VAE

    torch.manual_seed(0)
    cfg0 = t5.smoke_config(t5.Task5Config())
    assert cfg0.wm_lr_mult == 1.0
    vae_path = tmp_path / "vae.pt"
    torch.save({"vae": VAE(cfg0.vae_stage.vae).state_dict(), "vae_config": dataclasses.asdict(cfg0.vae_stage.vae)},
               vae_path)
    rng = np.random.default_rng(0)
    low = rng.integers(0, 256, (6 * 12, 64, 64, 3), dtype=np.uint8)
    seg = np.repeat(np.arange(6), 12)
    emb = rng.normal(size=(6, 768)).astype(np.float32)
    clip, params = torch.nn.utils.clip_grad_norm_, []

    def recording_clip(ps, max_norm, *a, **k):  # opt_G's parameters right before each of its steps (opt_G clips
        ps = list(ps)                           # at 10; the fine-tuned decoder's optimizer, at 1, is not recorded)
        if max_norm == 10.0:
            params.append([q.detach().clone() for q in ps])
        return clip(ps, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)

    def run(name, mult):
        cfg = t5.smoke_config(t5.Task5Config())
        cfg.max_steps, cfg.gan_hours, cfg.wm_lr_mult = 2, 100.0, mult  # schedule progress stays ~0
        params.clear()
        torch.manual_seed(0)
        t5.train_worldgan(cfg, vae_path, low, seg, emb, torch.device("cpu"), tmp_path / name)
        rows = [json.loads(line) for line in open(tmp_path / name / "metrics.jsonl")]
        opt = torch.load(tmp_path / name / "ckpt" / "latest.pt", weights_only=False)["opt_G"]
        return [r for r in rows if r.get("kind") == "train"], opt, [b - a for a, b in zip(*params[:2])]

    n_img = len(list(LatentGenerator(cfg0.G_img).parameters()))  # opt_G holds G_img's parameters, then G_wm's
    rows1, opt1, d1 = run("default", 1.0)
    assert len(opt1["param_groups"]) == 1 and len(opt1["param_groups"][0]["params"]) == len(d1)
    assert rows1 and all("wm_lr" not in r for r in rows1)
    rows3, opt3, d3 = run("x3", 3.0)
    groups = opt3["param_groups"]
    assert [len(g["params"]) for g in groups] == [n_img, len(d3) - n_img]
    assert groups[1]["lr"] == pytest.approx(3.0 * groups[0]["lr"], rel=1e-12)
    assert len(rows3) == 2 and all(r["wm_lr"] == pytest.approx(3.0 * r["lr"], rel=1e-12) for r in rows3)
    assert any(d.abs().sum() > 0 for d in d1[n_img:])
    for a, b in zip(d1[:n_img], d3[:n_img]):  # float32 steps near 1.0 round to ~1e-7: an absolute tolerance
        assert torch.allclose(b, a, rtol=1e-5, atol=3e-7), "the image generator's update changed"
    for a, b in zip(d1[n_img:], d3[n_img:]):
        assert torch.allclose(b, 3.0 * a, rtol=1e-3, atol=3e-7), "the world model's update is not 3x the default's"
    with pytest.raises(ValueError, match="wm_lr_mult"):
        run("zero", 0.0)


def test_sr_mapped_inputs_replace_degrade_only_when_asked(tmp_path, monkeypatch):
    """With an lr_map, the SR validation also scores mapped inputs (a diagnostic); training uses them only for the
    sr_mapped_prob fraction of each batch, and with sr_mapped_prob = 0 its batches are those of a run without one."""
    import json

    import torch.nn.functional as F

    t4, cfg, hr, rec, _ = _tiny_sr_setup(tmp_path, monkeypatch)
    cfg.max_steps = 3
    lr_map = lambda x: -F.avg_pool2d(x, 4)  # noqa: E731 - easy to tell apart from degrade(): a negative image
    bank = torch.from_numpy(hr[:-1]).permute(0, 3, 1, 2).contiguous()
    m = t4.map_bank(bank, lr_map, 4).float() / 127.5 - 1
    cands = torch.cat([m, m.flip(3)])

    def is_mapped(x):  # each sample: one of the mapped training frames, possibly mirrored
        return [bool((cands - s).abs().flatten(1).amax(1).min() < 1e-6) for s in x]

    torch.manual_seed(0)
    t4.train_sr(cfg, hr, torch.device("cpu"), tmp_path / "plain")
    plain, rec["inputs"] = rec["inputs"], []
    torch.manual_seed(0)
    t4.train_sr(cfg, hr, torch.device("cpu"), tmp_path / "diag", lr_map=lr_map)  # sr_mapped_prob = 0: diagnostic only
    assert all(torch.equal(a, b) for a, b in zip(rec["inputs"], plain)) and len(plain) == 3
    vals = [json.loads(l) for l in (tmp_path / "diag" / "metrics.jsonl").read_text().splitlines()]
    vals = [v for v in vals if v.get("kind") == "sr_val"]
    assert vals and all("lpips_sr_mapped" in v and "lpips_bicubic_mapped" in v for v in vals)
    assert not any(any(is_mapped(x)) for x in plain)

    rec["inputs"] = []
    cfg.sr_mapped_prob = 1.0
    t4.train_sr(cfg, hr, torch.device("cpu"), tmp_path / "all", lr_map=lr_map)
    assert len(rec["inputs"]) == 3 and all(all(is_mapped(x)) for x in rec["inputs"])


def test_task4_smoke_run_scores_its_images_in_a_second_feature_space(tmp_path, monkeypatch):
    """Offline Task 4 end to end (data -> base GAN -> SR -> final evaluation) on tiny synthetic shards.

    The final evaluation also gives the Frechet distance in CLIP B/32 image-embedding space (fd_clip_1024).
    Inception was trained on ImageNet labels, and FID can be lowered through ImageNet class information without
    better images; FFHQ is the main example, since ImageNet has no face class (Kynkaanniemi et al., ICLR 2023,
    arXiv 2203.06026). They recommend checking FID gains in a space that never saw ImageNet, such as CLIP's. The
    smoke run stands in random features for CLIP. fd_clip > 0 rules out comparing a set with itself."""
    import json

    import cocogoat.tasks.task4_hires as t4
    from cocogoat.data.ffhq import make_fake_shards

    monkeypatch.setattr(t4, "LOCAL_CACHE", tmp_path / "cache")
    shards = make_fake_shards(tmp_path / "shards", 2, 6, 128)
    run = tmp_path / "run"
    t4.main(["--smoke", "--local_shards", str(shards[0].parent), "--run_dir", str(run), "--device", "cpu"])
    final = json.loads((run / "eval" / "final_metrics.json").read_text())
    assert math.isfinite(final["fid_1024"]) and math.isfinite(final["fd_clip_1024"]) and final["fd_clip_1024"] > 0
    assert "fd_clip_1024" in (run / "eval" / "report.md").read_text()


def test_vae_adversarial_backward_matches_the_reference_with_one_pass_through_lpips_and_the_critic():
    """train_vae's adaptive weight (VQGAN) needs the gradients of the reconstruction loss and of the adversarial
    loss at the decoder's last layer. adaptive_weight took them with autograd.grad from the losses, so every step
    with the critic on ran the backward pass through LPIPS-VGG and through the critic twice (once more in
    loss.backward()): 44 of 469 GFLOP per 256 px image (bench/vae_cost.py). vae_backward takes each loss's
    gradient at x_rec once, gets both last-layer gradients from it through the last layer alone, and sends the
    combined gradient on into the VAE: the same weight and the same parameter gradients."""
    import torch.nn.functional as F

    from cocogoat.losses import rpgan_g_loss
    from cocogoat.losses.perceptual import PerceptualLoss
    from cocogoat.models.gan2d import Discriminator, DiscriminatorConfig
    from cocogoat.tasks.task2_world import adaptive_weight, vae_backward

    class Count(torch.autograd.Function):  # counts backward passes through a branch
        n: dict = {}

        @staticmethod
        def forward(ctx, t, key):
            ctx.key = key
            return t.view_as(t)

        @staticmethod
        def backward(ctx, g):
            Count.n[ctx.key] = Count.n.get(ctx.key, 0) + 1
            return g, None

    torch.manual_seed(0)
    vae = VAE(VAEConfig(channels=(8, 16), blocks=(1, 1), mid_blocks=1, heads=2, expansion=2.0, latent_channels=4))
    D = Discriminator(DiscriminatorConfig(resolution=32, channels={32: 8, 16: 8, 8: 8, 4: 8}, blocks=1, attn_res=(),
                                          heads=1, expansion=2.0)).requires_grad_(False)
    lpips = PerceptualLoss("cpu", random_weights=True)
    x = torch.rand(2, 3, 32, 32) * 2 - 1

    def losses():
        torch.manual_seed(1)  # the same posterior sample in both passes
        x_rec, mean, logvar, z = vae(x)
        x_rec = x_rec.float()
        nll = (x - x_rec).abs().mean() + Count.apply(lpips(x_rec, x), "lpips")
        reg = 1e-3 * kl_divergence(mean, logvar) + 0.5 * (vae.decode(F.avg_pool2d(z, 2)) - F.avg_pool2d(x, 2)).abs().mean()
        g_adv = rpgan_g_loss(D(x).detach(), Count.apply(D(x_rec), "critic"))
        return x_rec, nll, reg, g_adv

    x_rec, nll, reg, g_adv = losses()
    w_ref = adaptive_weight(nll, g_adv, vae.decoder.out.weight) * 0.1
    (nll + reg + w_ref * g_adv).backward()
    ref = {k: p.grad.clone() for k, p in vae.named_parameters()}
    assert Count.n == {"lpips": 2, "critic": 2}

    vae.zero_grad(set_to_none=True)
    Count.n = {}
    x_rec, nll, reg, g_adv = losses()
    w = vae_backward(x_rec, nll, reg, g_adv, vae.decoder.out.weight, 0.1)
    assert Count.n == {"lpips": 1, "critic": 1}
    assert torch.allclose(w, w_ref, rtol=1e-5) and float(w) > 0
    for k, p in vae.named_parameters():
        assert torch.allclose(p.grad, ref[k], rtol=1e-5, atol=1e-8), (k, (p.grad - ref[k]).abs().max())


def test_task5_latent_baselines_expose_shrinkage_toward_the_mean():
    """Latent MSE flatters a world model whose predictions shrink toward the mean latent: in a normalised latent
    space, predicting zeros scores ~1 at every horizon and alpha_k * (last context frame) beats copying it at every
    horizon (the Task 5 rehearsal's capped arm beat copy that way while its frames faded to black). The evaluation
    therefore logs the zero and shrunken-copy baselines, alpha_k fitted on training clips, and the energy ratio
    E[pred^2] / E[gt^2]. Checked on an AR(1) latent process z_{t+1} = rho z_t + sqrt(1 - rho^2) eps (unit variance),
    where alpha_k = rho^k, the shrunken copy's MSE is 1 - rho^(2k) and copy's is 2 (1 - rho^k)."""
    import cocogoat.tasks.task5_world_gan as t5

    g = torch.Generator().manual_seed(0)
    n, ctx, H, rho = 4000, 4, 8, 0.8
    frames = [torch.randn(n, 4, 2, 2, generator=g)]
    for _ in range(ctx + H - 1):
        frames.append(rho * frames[-1] + math.sqrt(1 - rho ** 2) * torch.randn(n, 4, 2, 2, generator=g))
    z = torch.stack(frames, 1)
    train, held = z[:3000], z[3000:]
    alpha = t5.fit_shrink(train, ctx)
    k = torch.arange(1, H + 1, dtype=torch.float32)
    assert alpha.shape == (H,) and torch.allclose(alpha, rho ** k, atol=0.03), alpha
    gt, last = held[:, ctx:], held[:, ctx - 1:ctx]
    for preds, energy in ((gt, 1.0), (torch.zeros_like(gt), 0.0), (0.5 * last.expand_as(gt), 0.25)):
        m = t5.latent_baselines(preds, gt, last, alpha)
        assert set(m) == {"zero_latent_mse", "shrunk_copy_latent_mse", "wm_latent_energy"}
        assert all(len(v) == H for v in m.values())
        assert np.allclose(m["wm_latent_energy"], energy, atol=0.06), m["wm_latent_energy"]
    zero, shrunk = np.array(m["zero_latent_mse"]), np.array(m["shrunk_copy_latent_mse"])
    copy = (last - gt).square().mean(dim=(0, 2, 3, 4)).numpy()
    assert np.allclose(zero, gt.square().mean(dim=(0, 2, 3, 4)).numpy(), atol=1e-6)
    assert np.allclose(shrunk, 1 - rho ** (2 * k.numpy()), atol=0.06), shrunk
    assert np.allclose(copy, 2 * (1 - rho ** k.numpy()), atol=0.08), copy
    assert (shrunk < copy).all() and (shrunk < zero + 0.02).all()


def test_task5_fixed_train_latents_are_the_same_every_session_and_leave_the_random_stream_alone():
    """The shrinkage factor is fitted on training clips drawn with their own generator: the same clips in every
    session (a resumed run logs comparable baselines) and no draw from the training stream (root cause 9 in the
    post-mortem: an evaluation that drew from it shifted the batches after every resume). A pixel ClipBank (encoded
    on the fly) and a LatentClipBank over the same frames give the same latents (the unmirrored copy)."""
    import cocogoat.tasks.task5_world_gan as t5
    from cocogoat.data.video import LatentClipBank

    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (5 * 10, 8, 8, 3), dtype=np.uint8)
    seg = np.repeat(np.arange(5), 10)

    def encode(x):  # (B,3,H,W) -> (B,2,2,2): a fixed linear map, any deterministic encoder will do
        return torch.nn.functional.avg_pool2d(x, 4)[:, :2]

    pix, lat = ClipBank(frames, seg, "cpu"), LatentClipBank(frames, seg, encode, "cpu", dtype=torch.float32)

    def enc_clips(x):  # (B,T,3,H,W) -> (B,T,C,h,w)
        return encode(x.flatten(0, 1)).view(*x.shape[:2], 2, 2, 2)

    state = torch.get_rng_state()
    a = t5.fixed_train_latents(pix, 6, 7, enc_clips)
    b = t5.fixed_train_latents(pix, 6, 7, enc_clips)
    c = t5.fixed_train_latents(lat, 6, 7, None)
    assert torch.equal(torch.get_rng_state(), state)
    assert a.shape == (7, 6, 2, 2, 2) and torch.equal(a, b)
    assert torch.allclose(a, c, atol=1e-6)
    starts = pix.valid_starts(6)
    assert len(t5.fixed_train_latents(pix, 6, 10 ** 6, enc_clips)) == len(starts)  # at most every clip once
    assert t5.fixed_train_latents(pix, 11, 7, enc_clips) is None  # no segment holds 11 frames
