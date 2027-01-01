"""CPU unit tests for the shared building blocks, losses and metrics."""

import numpy as np
import pytest
import torch

from cocogoat.data import diff_augment
from cocogoat.data.labels import spherical_kmeans
from cocogoat.losses import energy_score, gradient_penalty, haar_crps, multiscale_crps, rpgan_d_loss, rpgan_g_loss
from cocogoat.metrics.fid import frechet_distance, gaussian_stats, kid, precision_recall
from cocogoat.models.gan2d import Discriminator, DiscriminatorConfig, Generator, GeneratorConfig
from cocogoat.nn import InvertedBottleneck, MinibatchStd, SelfAttention2d
from cocogoat.train import EMA, cosine_interp, ema_beta, log_cosine_interp


def tiny_gd(res=32, num_classes=0, vec=0):
    chans = {4: 32, 8: 32, 16: 24, 32: 16, 64: 16, 128: 16, 256: 16}
    g = Generator(GeneratorConfig(resolution=res, z_dim=8, w_dim=16, cond_dim=8, blocks=1, expansion=2.0,
                                  channels={k: v for k, v in chans.items() if k <= res}, num_classes=num_classes,
                                  cond_vector_dim=vec))
    d = Discriminator(DiscriminatorConfig(resolution=res, blocks=1, expansion=2.0,
                                          channels={k: v for k, v in chans.items() if k <= res},
                                          num_classes=num_classes, cond_vector_dim=vec))
    return g, d


@pytest.mark.parametrize("res", [32, 64, 128])
def test_generator_discriminator_shapes(res):
    g, d = tiny_gd(res, num_classes=5)
    z = torch.randn(4, 8)
    c = torch.randint(0, 5, (4,))
    x = g(z, c)
    assert x.shape == (4, 3, res, res)
    assert d(x, c).shape == (4,)


def test_vector_conditioning():
    g, d = tiny_gd(32, vec=12)
    c = torch.randn(4, 12)
    x = g(torch.randn(4, 8), c)
    assert d(x, c).shape == (4,)


def test_blocks_start_as_identity():
    x = torch.randn(2, 16, 8, 8)
    assert torch.allclose(InvertedBottleneck(16)(x), x)
    assert torch.allclose(SelfAttention2d(16, heads=4)(x), x)


def test_r1_double_backward_through_discriminator():
    """R1/R2 need second-order grads through depthwise convs, attention, mbstd, unshuffle."""
    _, d = tiny_gd(32, num_classes=3)
    x = torch.randn(4, 3, 32, 32, requires_grad=True)
    c = torch.randint(0, 3, (4,))
    logits = d(diff_augment(x, "color,translation,cutout", 1.0), c)
    r1 = gradient_penalty(logits, x).mean()
    r1.backward()
    grads = [p.grad for p in d.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(gr).all() for gr in grads)


def test_gradient_penalty_value():
    x = torch.randn(3, 5, requires_grad=True)
    w = torch.randn(5)
    out = x @ w  # d out_i / d x_i = w  -> ||w||^2 per sample
    gp = gradient_penalty(out, x)
    assert torch.allclose(gp, w.square().sum().expand(3), atol=1e-5)


def test_rpgan_losses():
    r = torch.tensor([2.0, 1.0])
    f = torch.tensor([0.0, 1.0])
    assert rpgan_d_loss(r, f) < rpgan_g_loss(r, f)
    assert torch.isclose(rpgan_d_loss(r, r), torch.log(torch.tensor(2.0)))


def test_minibatch_std_shape():
    x = torch.randn(8, 6, 4, 4)
    assert MinibatchStd(4)(x).shape == (8, 7, 4, 4)
    assert MinibatchStd(4)(torch.randn(6, 6, 4, 4)).shape == (6, 7, 4, 4)  # group shrinks to divide batch


def test_diff_augment_preserves_shape_and_p0():
    x = torch.randn(4, 3, 16, 16)
    assert diff_augment(x, "color,translation,cutout", 1.0).shape == x.shape
    assert torch.equal(diff_augment(x, "color", 0.0), x)
    lat = torch.randn(4, 8, 8, 8)  # colour ops skipped for non-RGB tensors
    assert diff_augment(lat, "color,translation", 1.0).shape == lat.shape


def test_ema_and_schedules():
    m = torch.nn.Linear(2, 2)
    e = EMA(m)
    with torch.no_grad():
        m.weight.add_(1.0)
    e.update(m, 0.5)
    assert torch.allclose(e.model.weight, m.weight - 0.5)
    assert cosine_interp(1, 0, 0) == 1 and cosine_interp(1, 0, 1) == 0
    assert abs(log_cosine_interp(2, 0.2, 0.5) - (2 * 0.2) ** 0.5) < 1e-9
    assert 0 < ema_beta(256, 10, 10**6) < 1


def test_metrics_sanity():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(800, 16))
    b = rng.normal(size=(800, 16))
    c = rng.normal(size=(800, 16)) + 3
    mu_a, s_a = gaussian_stats(a)
    assert frechet_distance(mu_a, s_a, *gaussian_stats(b)) < frechet_distance(mu_a, s_a, *gaussian_stats(c))
    assert abs(kid(a, b, n_subsets=10, subset_size=200)[0]) < kid(a, c, n_subsets=10, subset_size=200)[0]
    p, r = precision_recall(a, b, k=3, device="cpu")
    assert p > 0.5 and r > 0.5
    p, r = precision_recall(a, a[:20].repeat(40, axis=0) + 1e-3 * rng.normal(size=(800, 16)), k=3, device="cpu")
    assert r < 0.3  # collapsed generator -> low recall


def test_spherical_kmeans():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(4, 8))
    x = np.concatenate([c + 0.05 * rng.normal(size=(50, 8)) for c in centers])
    x = torch.nn.functional.normalize(torch.tensor(x, dtype=torch.float32), dim=1)
    labels, c = spherical_kmeans(x, 4, iters=20)
    assert len(torch.unique(labels)) == 4
    for k in range(4):  # each true cluster maps to one label
        assert len(torch.unique(labels[k * 50:(k + 1) * 50])) == 1


def test_seam_ratio_detects_mirrored_latent_cells():
    from cocogoat.metrics.artifacts import seam_ratio

    g = torch.Generator().manual_seed(0)
    # smooth random images on a lattice not aligned with the 8-px cells (11x11 -> 64x64)
    smooth = torch.nn.functional.interpolate(torch.randn(16, 3, 11, 11, generator=g), size=64, mode="bicubic",
                                             align_corners=False)
    s = seam_ratio(smooth, 8)
    assert 0.8 < s["seam_v"] < 1.25 and 0.8 < s["seam_h"] < 1.25
    # what a latent x-flip does to a decoder that is not flip-equivariant: 8-px cells move to the mirrored
    # position but keep their own (unmirrored) content -> seams at every cell column only
    cells = smooth.unflatten(3, (8, 8))                # (N, C, H, cell index, x within cell)
    moved = cells.flip(3).flatten(3)
    s = seam_ratio(moved, 8)
    assert s["seam_v"] > 2.0 and s["seam_h"] < 1.25


def test_lpips_linear_weights_load_on_current_torch():
    """The lpips package ships its calibration weights in the legacy (non-zip) torch format, which
    torch.load(weights_only=True) - the default since torch 2.6 - refuses on recent torch versions.
    build_lpips must load them anyway (they are part of the installed package, not user data)."""
    from cocogoat.losses.perceptual import build_lpips

    net = build_lpips(random_backbone=True)  # random VGG backbone: no download; linear weights from the package
    w = torch.cat([lin.model[-1].weight.flatten() for lin in net.lins])
    assert (w >= 0).all() and w.abs().sum() > 0  # calibrated LPIPS weights are non-negative and loaded
    fresh = build_lpips(random_backbone=True, calibrated=False)
    w0 = torch.cat([lin.model[-1].weight.flatten() for lin in fresh.lins])
    assert not torch.allclose(w, w0)


def test_vae_floor_scores_decoded_reals_against_reals_at_eval_size():
    from cocogoat.metrics.fid import ImageEvaluator
    from cocogoat.tasks.task3_latent_gan import vae_floor_metrics

    g = torch.Generator().manual_seed(0)
    real = [torch.randn(2000, 4, generator=g) for _ in range(5)]
    same = [torch.randn(2000, 4, generator=g) for _ in range(5)]
    shifted = [torch.randn(2000, 4, generator=g) + 0.5 for _ in range(5)]
    ident = lambda x: x  # noqa: E731
    ev_real = ImageEvaluator(ident, iter(real), pr_size=10000)
    m_same = vae_floor_metrics(ev_real, ImageEvaluator(ident, iter(same), pr_size=10000))
    m_shift = vae_floor_metrics(ev_real, ImageEvaluator(ident, iter(shifted), pr_size=10000))
    assert m_same["vae_floor_n_fake"] == 10000
    assert m_same["vae_floor_fid"] < 0.01
    assert abs(m_shift["vae_floor_fid"] - 4 * 0.5 ** 2) < 0.05  # ||mean shift||^2 in 4 dims


def test_critic_logits_stay_exact_under_bf16_autocast_when_their_level_drifts():
    """RpGAN only sees logit differences, so nothing anchors the critic's output level. If the level drifts
    (simulated: output bias 1000), a bf16 output layer rounds logits to steps of 4-8 and the real-fake
    differences drown; the head must run in fp32."""
    torch.manual_seed(0)
    _, d = tiny_gd(32, num_classes=3)
    with torch.no_grad():
        d.out.bias.fill_(1000.0)
    x = torch.randn(8, 3, 32, 32)
    c = torch.randint(0, 3, (8,))
    with torch.no_grad():
        ref = d(x, c)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            low = d(x, c)
    assert low.dtype == torch.float32
    diff_ref, diff_low = ref - ref.mean(), low - low.mean()  # the part RpGAN sees
    # the trunk still runs in bf16, so allow its error, but not rounding of a ~1000 logit (step 4-8)
    assert (diff_low - diff_ref).abs().max() < 0.25 * diff_ref.std() + 0.05


def test_d_step_reports_logit_level_and_pair_spread():
    from cocogoat.tasks.task1_gan64 import PixelCritic
    from cocogoat.train.adversarial import AdversarialTrainer, CriticSlot, make_adam

    torch.manual_seed(0)
    _, d = tiny_gd(32)
    slot = CriticSlot("img", PixelCritic(d, "", 0.0), make_adam(d.parameters(), 1e-4, 0.99), gamma=1.0)
    tr = AdversarialTrainer([slot], torch.device("cpu"), amp=False, reg_every=4)
    real, fake = torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        lr_, lf_ = d(real), d(fake)
    st = tr.d_step({"img": real}, {"img": fake}, None, step=1)
    assert torch.isclose(st["img/pair_std"], (lr_ - lf_).std(), atol=1e-5)
    assert torch.isclose(st["img/logit_mean"], torch.cat([lr_, lf_]).mean(), atol=1e-5)


def test_transitional_conditioning_scales_the_class_input_and_saves_no_new_state():
    """Shahbazi et al. 2022 (arXiv 2201.06578): G(S(z) + lambda E(c)); the critic returns an unconditional and a
    class score. At lambda 0 the generator ignores the class. Neither model gains a saved tensor, so checkpoints of
    the other tasks that share these classes (Tasks 2, 4, 5) still load."""
    from cocogoat.train import EMA

    torch.manual_seed(0)
    g, d = tiny_gd(32, num_classes=5)
    keys_g, keys_d = set(g.state_dict()), set(d.state_dict())
    z = torch.randn(4, 8).repeat(2, 1)
    c = torch.tensor([0, 1, 2, 3, 4, 3, 2, 1])
    with torch.no_grad():
        full = g(z, c)
        g.cond_scale.fill_(0.0)
        none = g(z, c)
        g.cond_scale.fill_(0.5)
        half = g(z, c)
    assert torch.allclose(none[:4], none[4:])  # same z, other classes: the same image
    assert not torch.allclose(full[:4], full[4:], atol=1e-4)
    assert not torch.allclose(half, full, atol=1e-5) and not torch.allclose(half, none, atol=1e-5)
    ema = EMA(g)
    g.cond_scale.fill_(0.3)
    ema.update(g, 0.9)
    assert ema.model.cond_scale.item() == pytest.approx(0.3)  # the EMA copy follows the schedule

    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        one = d(x, c)
        d.two_branch = True
        two = d(x, c)
    assert one.shape == (8,) and two.shape == (8, 2)
    assert torch.allclose(two.sum(1), one, atol=1e-5)  # psi + class score is the usual projection logit
    assert set(g.state_dict()) == keys_g and set(d.state_dict()) == keys_d


def test_trainer_weights_the_class_branch_of_a_two_branch_critic():
    """[B, 2] logits: L = L_uc + w L_c, each branch its own RpGAN pair; R1/R2 and the health statistics use
    psi + w * class score. At w = 0 a critic step leaves the class embedding where it was."""
    from cocogoat.tasks.task1_gan64 import PixelCritic
    from cocogoat.train.adversarial import AdversarialTrainer, CriticSlot, _branch_loss, make_adam

    torch.manual_seed(0)
    _, d = tiny_gd(32, num_classes=5)
    d.two_branch = True
    slot = CriticSlot("img", PixelCritic(d, "", 0.0), make_adam(d.parameters(), 1e-3, 0.99), gamma=1.0,
                      class_weight=0.0)
    tr = AdversarialTrainer([slot], torch.device("cpu"), amp=False, reg_every=2)  # even steps add R1/R2
    real, fake, c = torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32), torch.randint(0, 5, (8,))
    emb = [p.detach().clone() for p in d.cmap.parameters()]
    head = d.out.weight.detach().clone()
    tr.d_step({"img": real}, {"img": fake}, c, step=0)
    assert emb and all(torch.equal(a, b) for a, b in zip(emb, d.cmap.parameters()))
    assert not torch.equal(head, d.out.weight)

    slot.class_weight = 0.5
    with torch.no_grad():
        lr_, lf_ = d(real, c), d(fake, c)
    st = tr.d_step({"img": real}, {"img": fake}, c, step=1)
    assert torch.isclose(st["img/d_loss"], rpgan_d_loss(lr_[:, 0], lf_[:, 0])
                         + 0.5 * rpgan_d_loss(lr_[:, 1], lf_[:, 1]), atol=1e-6)
    assert torch.isclose(st["img/d_loss_c"], rpgan_d_loss(lr_[:, 1], lf_[:, 1]), atol=1e-6)
    diff = (lr_[:, 0] + 0.5 * lr_[:, 1]) - (lf_[:, 0] + 0.5 * lf_[:, 1])
    assert torch.isclose(st["img/gap"], diff.mean(), atol=1e-5)
    assert torch.isclose(st["img/pair_std"], diff.std(), atol=1e-5)

    xr = real.clone().requires_grad_(True)
    lg = d(xr, c)
    r1 = gradient_penalty(lg[:, 0] + 0.5 * lg[:, 1], xr).mean().detach()
    st = tr.d_step({"img": real}, {"img": fake}, c, step=2)
    assert torch.isclose(st["img/r1"], r1, rtol=1e-4)

    with torch.no_grad():
        lr_, lf_ = d(real, c), d(fake, c)
    g_loss, _ = tr.g_adversarial_loss({"img": real}, {"img": fake}, c)
    assert torch.isclose(g_loss, rpgan_g_loss(lr_[:, 0], lf_[:, 0])
                         + 0.5 * rpgan_g_loss(lr_[:, 1], lf_[:, 1]), atol=1e-6)
    with pytest.raises(AssertionError, match=r"\[B\] or \[B, 2\]"):  # e.g. patch logits are not read as branches
        _branch_loss(rpgan_d_loss, torch.zeros(8, 3), torch.zeros(8, 3), 1.0)


def test_task1_class_weight_ramps_over_its_window():
    from cocogoat.tasks.task1_gan64 import transition_weight

    assert transition_weight(0.05, ()) == 1.0  # no window: conditional from the start
    assert [transition_weight(p, (0.1, 0.3)) for p in (0.0, 0.1, 0.2, 0.3, 0.9)] == pytest.approx([0, 0, 0.5, 1, 1])


def test_task3_holds_r1_r2_weights_constant():
    """The Colab run's image critic diverged once gamma_img decayed below ~0.4, and a bench stress test
    (gamma 2 -> 0.2 from a shared checkpoint) doubled the critic's pair spread and worsened FD."""
    from cocogoat.tasks.task3_latent_gan import Task3Config

    cfg = Task3Config()
    assert cfg.gamma_img[0] == cfg.gamma_img[1] == 2.0
    assert cfg.gamma_lat[0] == cfg.gamma_lat[1] == 1.0


def test_random_crops_are_independent_windows_of_each_sample():
    from cocogoat.data.augment import crops_at, random_crops

    x = torch.randn(6, 3, 12, 10)
    oy, ox = torch.tensor([0, 1, 4, 2, 0, 6]), torch.tensor([0, 3, 0, 4, 2, 4])
    ref = torch.stack([x[i, :, oy[i]:oy[i] + 6, ox[i]:ox[i] + 6] for i in range(len(x))])
    assert torch.equal(crops_at(x, oy, ox, 6), ref)
    torch.manual_seed(0)
    c = random_crops(x, 6)
    assert c.shape == (6, 3, 6, 6) and c.is_contiguous()
    for i in range(len(x)):  # each crop is a window of its own sample
        wins = x[i].unfold(1, 6, 1).unfold(2, 6, 1)  # 3, 7, 5, 6, 6
        assert (wins == c[i][:, None, None]).flatten(3).all(-1).all(0).any()
    assert random_crops(x, 0) is x and random_crops(x, 12) is x


def test_notebooks_are_what_their_generator_writes():
    """notebooks/*.ipynb come from tools/make_notebooks.py: an edit made to a notebook alone would be undone the
    next time the generator runs."""
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("make_notebooks", root / "tools" / "make_notebooks.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    for name, nb in mk.NOTEBOOKS.items():
        assert (root / "notebooks" / name).read_text() == json.dumps(nb, indent=1, ensure_ascii=False) + "\n", name


def test_energy_score_prefers_the_true_distribution_where_mse_prefers_its_mean():
    """Targets y ~ N(0, I); candidate models: the true one, the collapsed mean (MSE's optimum, what fades to black
    through the decoder), a shrunken one and an over-dispersed one. Single-sample MSE ranks the mean first; the
    energy score (RMS scale) ranks the true model first. Values for large event sizes: sqrt(1 + s2) - sqrt(s2 / 2)
    for model variance s2, i.e. true 0.707, shrunken (0.25) 0.764, over-dispersed (4) 0.822, mean 1.0."""
    g = torch.Generator().manual_seed(0)
    y = torch.randn(20000, 64, generator=g)
    models = {name: sd * torch.randn(2, 20000, 64, generator=g)
              for name, sd in (("true", 1.0), ("shrunk", 0.5), ("over", 2.0))}
    models["mean"] = torch.zeros(2, 20000, 64)
    es = {k: energy_score(x, y, event_dims=1).item() for k, x in models.items()}
    mse = {k: (x[0] - y).square().mean().item() for k, x in models.items()}
    assert min(mse, key=mse.get) == "mean"
    assert min(es, key=es.get) == "true"
    for k, want in (("true", 0.707), ("shrunk", 0.764), ("over", 0.822), ("mean", 1.0)):
        assert abs(es[k] - want) < 0.01, (k, es[k])
    # more samples per input give the same (unbiased) estimate
    x4 = torch.randn(4, 20000, 64, generator=g)
    assert abs(energy_score(x4, y, event_dims=1).item() - 0.707) < 0.01


def test_energy_score_scores_each_event_jointly_and_keeps_gradients_finite():
    g = torch.Generator().manual_seed(1)
    y = torch.randn(3, 5, 2, 4, 4, generator=g)  # (batch, time, C, H, W): one event per frame
    x = torch.randn(2, 3, 5, 2, 4, 4, generator=g)
    per_frame = lambda d: d.square().mean(dim=(-3, -2, -1)).sqrt()  # noqa: E731
    want = (0.5 * (per_frame(x[0] - y) + per_frame(x[1] - y)) - 0.5 * per_frame(x[0] - x[1])).mean()
    assert torch.allclose(energy_score(x, y, event_dims=3), want, atol=1e-5)
    # a sample that equals its target (zero distance) must not give NaN or infinite gradients
    xs = torch.stack([y, y + 1]).requires_grad_(True)
    energy_score(xs, y, event_dims=3).backward()
    assert torch.isfinite(xs.grad).all()
    with pytest.raises(ValueError):
        energy_score(x[:1], y, event_dims=3)  # one sample cannot estimate the spread term


def test_almost_fair_energy_score_constrains_the_stray_sample():
    """The fair (unbiased) form with two samples is 0 when one sample equals the target, whatever the other one is
    (the degeneracy Lang et al. report for the fair CRPS, AIFS-CRPS); the almost fair form (alpha = 0.95, their
    training value) grows with the stray sample's distance. alpha = 1 is the fair form."""
    y = torch.zeros(1, 16)
    fair, almost = [], []
    for d in (1.0, 4.0):
        x = torch.stack([y, y + d])
        fair.append(energy_score(x, y, event_dims=1).item())
        almost.append(energy_score(x, y, event_dims=1, alpha=0.95).item())
    assert max(abs(v) for v in fair) < 1e-5
    assert abs(almost[0] - 0.0125) < 1e-4 and abs(almost[1] - 0.05) < 1e-4  # 0.0125 x the distance (RMS units)
    x = torch.randn(3, 5, 16)
    assert torch.allclose(energy_score(x, y.expand(5, 16), 1, alpha=1.0), energy_score(x, y.expand(5, 16), 1))


def test_multiscale_crps_sees_dependence_that_per_element_crps_cannot():
    """Targets: one blob at a random position on an 8x8 grid (4 channels). Candidate: every element drawn from its
    true marginal distribution, independently of the others (what a generator trained on per-element CRPS can
    settle on). Per-element CRPS scores it like the truth; pooling at scales 2-8 turns the missing dependence into
    wrong marginals of the pooled values, so the multi-scale CRPS ranks the truth first."""
    g = torch.Generator().manual_seed(0)
    n, C, S = 3000, 4, 8
    yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing="ij")
    cen = torch.stack([yy.flatten(), xx.flatten()], 1)
    blobs = torch.exp(-((yy[None] - cen[:, 0, None, None]) ** 2 + (xx[None] - cen[:, 1, None, None]) ** 2) / 2.0)
    chan = torch.randn(C, generator=g)

    def draw(m):
        k = torch.randint(S * S, (m,), generator=g)
        return chan[None, :, None, None] * blobs[k][:, None] + 0.05 * torch.randn(m, C, S, S, generator=g)

    y = draw(n)
    true = torch.stack([draw(n), draw(n)])
    pool = draw(20000).reshape(20000, -1)
    pick = torch.randint(20000, (2, n, pool.shape[1]), generator=g)
    indep = pool[pick, torch.arange(pool.shape[1])].reshape(2, n, C, S, S)
    per_element = [multiscale_crps(x, y, scales=(1,)).item() for x in (true, indep)]
    multi = [multiscale_crps(x, y, scales=(1, 2, 4, 8)).item() for x in (true, indep)]
    assert abs(per_element[1] / per_element[0] - 1) < 0.02, per_element
    assert multi[1] / multi[0] - 1 > 0.05, multi
    # scale 1 alone is the per-element energy score (CRPS)
    assert abs(per_element[0] - energy_score(true.unsqueeze(-1), y.unsqueeze(-1), event_dims=1).item()) < 1e-5


def test_haar_crps_sees_orientation_that_multiscale_crps_cannot():
    """Targets: a left-right sign pattern [[1, -1], [1, -1]] times a random sign. Candidate: the top-bottom pattern
    [[1, 1], [-1, -1]] times a random sign. Every element is +-1 with probability 1/2 and every 2x2 average is 0 in
    both, so multiscale_crps scores them alike; the half-cell differences (left - right: +-2 vs 0, top - bottom:
    0 vs +-2) separate them. All 8 sign combinations of (sample 1, sample 2, target) enumerated, so the scores are
    the exact expectations: per-element 0.5, averages 0, left-right 1 vs 2, top-bottom 0 vs 1, diagonal 0, i.e.
    multi-scale CRPS 0.25 for both, Haar CRPS 0.3 for the truth and 0.7 for the candidate."""
    lr = torch.tensor([[1.0, -1.0], [1.0, -1.0]])
    sg = torch.tensor([[a, b, c] for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)])[..., None, None, None]
    y = sg[:, 2] * lr
    true, other = (torch.stack([sg[:, 0] * p, sg[:, 1] * p]) for p in (lr, lr.T.contiguous()))
    ms = [multiscale_crps(x, y, scales=(1, 2)).item() for x in (true, other)]
    hc = [haar_crps(x, y, scales=(1, 2)).item() for x in (true, other)]
    assert abs(ms[0] - 0.25) < 1e-4 and abs(ms[1] - 0.25) < 1e-4, ms
    assert abs(hc[0] - 0.3) < 1e-4 and abs(hc[1] - 0.7) < 1e-4, hc
    # the same patterns one scale up (each element a constant 2x2 cell of a 4x4 frame): terms per-element 0.5,
    # scale-2 averages 0.5, scale-2 differences 0, scale-4 averages 0, scale-4 differences (1, 0, 0) vs (2, 1, 0)
    up = torch.ones(2, 2)
    y4, true4, other4 = (torch.kron(t.reshape(-1, 2, 2), up).reshape(*t.shape[:-2], 4, 4) for t in (y, true, other))
    hc4 = [haar_crps(x, y4, scales=(1, 2, 4)).item() for x in (true4, other4)]
    assert abs(hc4[0] - 2 / 9) < 1e-4 and abs(hc4[1] - 4 / 9) < 1e-4, hc4
    # without detail terms (scale 1 only) it is the per-element CRPS, as multiscale_crps
    assert torch.equal(haar_crps(true, y, scales=(1,)), multiscale_crps(true, y, scales=(1,)))
    with pytest.raises(ValueError):
        haar_crps(true, y, scales=(1, 4))

