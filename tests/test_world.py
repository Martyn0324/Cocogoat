"""CPU tests for the VAE, world model and video utilities."""

import numpy as np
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
