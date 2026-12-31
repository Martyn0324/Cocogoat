"""Array-to-uint8 conversion of the user's datasets and the evaluation GIF writer."""

import numpy as np
import pytest
import torch

from cocogoat.data.images import load_array_images


def _video(n=600, black=500, seed=0):
    """uint8 frames whose first ``black`` frames are black (like Shelter's intro)."""
    rng = np.random.default_rng(seed)
    v = rng.integers(0, 256, size=(n, 16, 16, 3), dtype=np.uint8)
    v[:black] = 0
    return v


def _save(tmp_path, arr, kind):
    if kind == "npz":
        path = tmp_path / "data.npz"
        np.savez_compressed(path, frames=arr)
    else:
        path = tmp_path / "data.npy"
        np.save(path, arr)
    return path


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@pytest.mark.parametrize("kind", ["npz", "npy"])
@pytest.mark.parametrize("encoding", ["unit", "signed", "255", "imagenet", "unit_nchw"])
def test_float_arrays_decode_to_the_original_pixels(tmp_path, kind, encoding):
    u8 = _video()
    x = u8.astype(np.float32)
    enc = {"unit": x / 255, "signed": x / 127.5 - 1, "255": x, "imagenet": (x / 255 - MEAN) / STD,
           "unit_nchw": (x / 255).transpose(0, 3, 1, 2)}[encoding]
    out = np.asarray(load_array_images(_save(tmp_path, enc, kind), cache_dir=tmp_path / "cache", chunk=128))
    assert out.shape == u8.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - u8.astype(int)).max() <= 1


def test_faulty_cache_is_rebuilt(tmp_path):
    u8 = _video()
    path = _save(tmp_path, u8.astype(np.float32) / 255, "npz")
    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "data_u8.npy", (u8 > 127).astype(np.uint8))  # what the old conversion produced: values 0/1
    out = np.asarray(load_array_images(path, cache_dir=cache, chunk=128))
    assert np.array_equal(out, u8)


def test_black_dataset_raises(tmp_path):
    path = _save(tmp_path, np.zeros((40, 8, 8, 3), np.float32), "npz")
    with pytest.raises(ValueError, match="black"):
        load_array_images(path, cache_dir=tmp_path / "cache")


def test_video_gif(tmp_path):
    from PIL import Image

    from cocogoat.train.utils import save_video_gif

    vids = torch.rand(4, 7, 3, 8, 8) * 2 - 1
    colours = torch.zeros(4, 7, 3, dtype=torch.uint8)
    colours[:, 3:] = torch.tensor([220, 0, 0], dtype=torch.uint8)
    save_video_gif(vids, tmp_path / "v.gif", nrow=2, fps=5, borders=colours)
    im = Image.open(tmp_path / "v.gif")
    assert im.n_frames == 7 and im.size == (2 * 12, 2 * 12)


def test_image_bank_can_tile_class_lists_so_minibatch_std_groups_share_a_class():
    """Task 1's blind spot: MinibatchStd groups samples i, i + n/g, ... of a batch; with classes drawn independently
    a group rarely holds one class twice, so the feature cannot see a class collapsing to one image. With
    tile_classes=g the class list of length n/g is tiled g times: every group shares one class, and a batch whose
    classes each repeat one image gives a zero feature (it does not without tiling)."""
    from cocogoat.data.images import GPUImageBank
    from cocogoat.nn import MinibatchStd

    counts = [40, 25, 20, 10, 5]  # uneven classes
    labels = np.concatenate([np.full(c, k) for k, c in enumerate(counts)]).astype(np.int64)
    n_img = len(labels)
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(n_img, 4, 4, 3), dtype=np.uint8)
    imgs[..., 0] = np.arange(n_img)[:, None, None]  # channel 0 encodes the image index
    bank = GPUImageBank(imgs, labels, device="cpu", xflip=False)
    gen = torch.Generator().manual_seed(0)
    seen, cls_hist = torch.zeros(n_img), torch.zeros(len(counts))
    for _ in range(400):
        x, y = bank.sample(32, generator=gen, tile_classes=4)
        assert torch.equal(y, y[:8].repeat(4))  # sample i has the class of sample i mod 8
        idx = ((x[:, 0, 0, 0] + 1) * 127.5).round().long()
        assert torch.equal(torch.from_numpy(labels)[idx], y)  # each image belongs to its label
        seen += torch.bincount(idx, minlength=n_img)
        cls_hist += torch.bincount(y[:8], minlength=len(counts))
    assert (seen > 0).all()  # every image of every class is drawn
    freq, prior = cls_hist / cls_hist.sum(), torch.tensor(counts, dtype=torch.float) / n_img
    assert (freq - prior).abs().max() < 0.03, (freq, prior)  # classes in proportion to their size

    # one image per class ("collapsed" fakes): zero within-group spread only when the groups share a class
    collapsed = GPUImageBank(np.stack([imgs[labels == k][0] for k in labels]), labels, device="cpu", xflip=False)
    mbstd = MinibatchStd(4)
    x_tiled, _ = collapsed.sample(32, generator=gen, tile_classes=4)
    x_plain, _ = collapsed.sample(32, generator=gen)
    f_tiled, f_plain = mbstd(x_tiled)[:, -1].mean(), mbstd(x_plain)[:, -1].mean()
    assert f_tiled < 1e-3 < 0.1 < f_plain, (f_tiled, f_plain)
    with pytest.raises(AssertionError, match="multiple"):
        bank.sample(30, tile_classes=4)
