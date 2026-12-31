"""Building blocks shared by every model in the project.

Design notes (see docs/superpowers/specs/2026-11-05-cocogoat-revival-design.md):

* Residual branches are *normalization-free* and use a Fix-up / SkipInit style
  initialization (last layer of every residual branch starts at zero), as in R3GAN
  (Huang et al., NeurIPS 2024).  The network therefore starts as an identity map plus
  the stem, and gradient penalties (R1/R2) are not disturbed by batch statistics.
* Convolutions are depthwise-separable inverted bottlenecks (1x1 expand -> depthwise
  kxk -> 1x1 project), the MobileNetV2/ConvNeXt recipe.
* Attention is multi-head self-attention with pre-RMSNorm and QK-normalization
  (stabilises the logit scale).  ``double_backward_safe=True`` uses an explicit
  softmax(QK^T)V implementation, because fused SDPA kernels do not support the
  second-order gradients that R1/R2 penalties need in the discriminator.
* Conditioning enters through FiLM (per-channel scale/shift), zero-initialised so
  that every conditional block starts as its unconditional counterpart.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F

LRELU_SLOPE = 0.2


def lrelu(x: torch.Tensor) -> torch.Tensor:
    return F.leaky_relu(x, LRELU_SLOPE)


def kaiming_(module: nn.Module) -> nn.Module:
    """He-normal init for LeakyReLU(0.2) layers; zero bias."""
    nn.init.kaiming_normal_(module.weight, a=LRELU_SLOPE, mode="fan_in", nonlinearity="leaky_relu")
    if getattr(module, "bias", None) is not None:
        nn.init.zeros_(module.bias)
    return module


def zero_(module: nn.Module) -> nn.Module:
    nn.init.zeros_(module.weight)
    if getattr(module, "bias", None) is not None:
        nn.init.zeros_(module.bias)
    return module


def run_block(block: nn.Module, *args, checkpoint: bool = False, **kwargs):
    """Call ``block``; with ``checkpoint`` (and autograd recording) keep only its inputs for backward and
    recompute its activations there (exact gradients, one extra forward of the block)."""
    if checkpoint and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(block, *args, use_reentrant=False, **kwargs)
    return block(*args, **kwargs)


def normalize_2nd_moment(x: torch.Tensor, dim: int = 1, eps: float = 1e-8) -> torch.Tensor:
    return x * (x.square().mean(dim=dim, keepdim=True) + eps).rsqrt()


class RMSNorm(nn.Module):
    """RMS normalisation over the last dimension (per token, per sample)."""

    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * (x.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        x = x.to(dtype)
        return x * self.weight.to(dtype) if self.weight is not None else x


class FiLM(nn.Module):
    """x * (1 + scale(w)) + shift(w), zero-initialised (identity at init)."""

    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.proj = zero_(nn.Linear(cond_dim, 2 * channels))

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(w).chunk(2, dim=-1)
        if x.ndim == 4:  # B,C,H,W
            return x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        if x.ndim == 3:  # B,N,C
            return x * (1 + scale[:, None, :]) + shift[:, None, :]
        return x * (1 + scale) + shift


# --------------------------------------------------------------------------------------
# Depthwise convolution with a cheap second derivative
# --------------------------------------------------------------------------------------
# PyTorch's double backward of a grouped convolution computes the weight term one group at
# a time (a loop over all channels for depthwise convs), which makes R1/R2 penalties through
# depthwise layers extremely slow on GPU.  Inside ``depthwise_shift_mode()`` (used for the
# regularisation passes only) depthwise convs are evaluated as a sum of k*k shifted,
# per-channel-scaled copies of the input: mathematically identical, and every op in the graph
# is element-wise, so the second derivative is cheap.

_DW_SHIFT = False


class depthwise_shift_mode:  # noqa: N801 - used as a context manager
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.prev = False

    def __enter__(self):
        global _DW_SHIFT
        self.prev, _DW_SHIFT = _DW_SHIFT, self.enabled
        return self

    def __exit__(self, *exc):
        global _DW_SHIFT
        _DW_SHIFT = self.prev
        return False


def depthwise_conv_shift(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, padding: int) -> torch.Tensor:
    k = weight.shape[-1]
    h, w = x.shape[-2:]
    xp = F.pad(x, (padding, padding, padding, padding))
    wk = weight[:, 0].to(x.dtype)
    out = None
    for i in range(k):
        for j in range(k):
            term = xp[:, :, i:i + h, j:j + w] * wk[:, i, j].view(1, -1, 1, 1)
            out = term if out is None else out + term
    if bias is not None:
        out = out + bias.to(x.dtype).view(1, -1, 1, 1)
    return out


def benchmark_shift_for_regularization(device: torch.device, channels: int = 256, res: int = 32,
                                       batch: int = 64, reps: int = 3) -> tuple[bool, dict]:
    """Time an R1-style double backward through a depthwise layer with and without the shift
    implementation on ``device``; returns (use_shift, timings_ms)."""
    import time as _time

    conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels).to(device)
    times = {}
    for mode in (False, True):
        for it in range(reps + 1):
            if it == 1:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = _time.time()
            x = torch.randn(batch, channels, res, res, device=device, requires_grad=True)
            with depthwise_shift_mode(mode), torch.autocast(device.type, dtype=torch.bfloat16,
                                                           enabled=device.type == "cuda"):
                y = depthwise(conv, x)
            (g,) = torch.autograd.grad(y.float().square().sum(), x, create_graph=True)
            g.square().sum().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times["shift" if mode else "native"] = (_time.time() - t0) / reps * 1000
    return times["shift"] < times["native"], times


def depthwise(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    if _DW_SHIFT and conv.groups == conv.in_channels == conv.out_channels and conv.stride == (1, 1):
        return depthwise_conv_shift(x, conv.weight, conv.bias, conv.padding[0])
    return conv(x)


class InvertedBottleneck(nn.Module):
    """Normalization-free depthwise-separable residual block.

    out = x + PW2( act( DW( act( FiLM( PW1(x) ) ) ) ) )
    """

    def __init__(self, channels: int, expansion: float = 2.0, kernel: int = 3, cond_dim: int | None = None,
                 zero_init: bool = True):
        super().__init__()
        hidden = int(round(channels * expansion))
        self.pw1 = kaiming_(nn.Conv2d(channels, hidden, 1))
        self.film = FiLM(cond_dim, hidden) if cond_dim else None
        self.dw = kaiming_(nn.Conv2d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden))
        self.pw2 = nn.Conv2d(hidden, channels, 1)
        if zero_init:
            zero_(self.pw2)
        else:
            kaiming_(self.pw2)

    def forward(self, x: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        h = self.pw1(x)
        if self.film is not None and w is not None:
            h = self.film(h, w)
        h = depthwise(self.dw, lrelu(h))
        h = self.pw2(lrelu(h))
        return x + h


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, double_backward_safe: bool) -> torch.Tensor:
    """Multi-head attention on (B, heads, N, d) tensors."""
    if double_backward_safe:
        scale = q.shape[-1] ** -0.5
        logits = torch.matmul(q, k.transpose(-1, -2)) * scale
        return torch.matmul(logits.softmax(dim=-1), v)
    return F.scaled_dot_product_attention(q, k, v)


class SelfAttention2d(nn.Module):
    """Pre-RMSNorm multi-head self-attention over the H*W tokens of a feature map."""

    def __init__(self, channels: int, heads: int = 4, cond_dim: int | None = None, double_backward_safe: bool = False):
        super().__init__()
        assert channels % heads == 0, (channels, heads)
        self.heads = heads
        self.head_dim = channels // heads
        self.norm = RMSNorm(channels, affine=cond_dim is None)
        self.film = FiLM(cond_dim, channels) if cond_dim else None
        self.qkv = nn.Linear(channels, 3 * channels)
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = zero_(nn.Linear(channels, channels))
        self.double_backward_safe = double_backward_safe

    def forward(self, x: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        b, c, h, wd = x.shape
        t = x.flatten(2).transpose(1, 2)  # B,N,C
        y = self.norm(t)
        if self.film is not None and w is not None:
            y = self.film(y, w)
        q, k, v = self.qkv(y).view(b, h * wd, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        o = attention(q, k, v, self.double_backward_safe)
        o = o.transpose(1, 2).reshape(b, h * wd, c)
        o = self.proj(o)
        return x + o.transpose(1, 2).reshape(b, c, h, wd)


class MinibatchStd(nn.Module):
    """StyleGAN minibatch standard-deviation feature (lets D see sample diversity)."""

    def __init__(self, group_size: int = 4, num_features: int = 1):
        super().__init__()
        self.group_size = group_size
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        g = min(self.group_size, n)
        while n % g:
            g -= 1
        f = self.num_features
        y = x.float().reshape(g, -1, f, c // f, h, w)
        y = y - y.mean(dim=0)
        y = y.square().mean(dim=0)
        y = (y + 1e-8).sqrt()
        y = y.mean(dim=[2, 3, 4])
        y = y.reshape(-1, f, 1, 1).to(x.dtype)
        y = y.repeat(g, 1, h, w)
        return torch.cat([x, y], dim=1)


class UpStage(nn.Module):
    """Bilinear x2 upsampling followed by a 1x1 channel projection (alias-friendly)."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, 1)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.proj(x)


class DownStage(nn.Module):
    """PixelUnshuffle (lossless space-to-channel) followed by a 1x1 channel mix."""

    def __init__(self, cin: int, cout: int, factor: int = 2):
        super().__init__()
        self.factor = factor
        self.proj = nn.Conv2d(cin * factor * factor, cout, 1)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.pixel_unshuffle(x, self.factor))


class MLP(nn.Module):
    def __init__(self, dims: list[int], final_act: bool = True):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(kaiming_(nn.Linear(dims[i], dims[i + 1])))
        self.layers = nn.ModuleList(layers)
        self.final_act = final_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1 or self.final_act:
                x = lrelu(x)
        return x


class ConditionEmbedding(nn.Module):
    """Embeds integer class ids (nn.Embedding) or continuous vectors (Linear), or both.

    Integer tensors go through the table, floating tensors through the projection.
    """

    def __init__(self, dim: int, num_classes: int = 0, vector_dim: int = 0):
        super().__init__()
        self.num_classes = num_classes
        self.vector_dim = vector_dim
        self.table = nn.Embedding(num_classes, dim) if num_classes else None
        self.lin = nn.Linear(vector_dim, dim) if vector_dim else None
        if self.table is not None:
            nn.init.normal_(self.table.weight, std=1.0)
        if self.lin is not None:
            nn.init.xavier_uniform_(self.lin.weight)
            nn.init.zeros_(self.lin.bias)

    @property
    def enabled(self) -> bool:
        return bool(self.num_classes or self.vector_dim)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        if c.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
            assert self.table is not None, "integer condition given but num_classes == 0"
            return self.table(c.long())
        assert self.lin is not None, "vector condition given but vector_dim == 0"
        return self.lin(c.to(self.lin.weight.dtype))


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def resolution_stages(res: int, base: int = 4) -> list[int]:
    """[4, 8, ..., res] for power-of-two resolutions."""
    n = int(math.log2(res // base))
    assert base * 2 ** n == res, f"resolution {res} must be {base} * 2^k"
    return [base * 2 ** i for i in range(n + 1)]


# --------------------------------------------------------------------------------------
# Autoencoder blocks (normalisation is fine here: no gradient penalty acts on these nets)
# --------------------------------------------------------------------------------------

class LayerNorm2d(nn.Module):
    """Per-pixel LayerNorm over channels for NCHW tensors (ConvNeXt 'channels_first' LN)."""

    def __init__(self, channels: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels)) if affine else None
        self.bias = nn.Parameter(torch.zeros(channels)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        u = x.mean(dim=1, keepdim=True)
        s = (x - u).square().mean(dim=1, keepdim=True)
        x = ((x - u) * (s + self.eps).rsqrt()).to(dtype)
        if self.weight is not None:
            x = x * self.weight.to(dtype)[:, None, None] + self.bias.to(dtype)[:, None, None]
        return x


class GRN(nn.Module):
    """Global Response Normalization (ConvNeXt V2, Woo et al., CVPR 2023), for NCHW tensors: each channel's L2 norm
    over all positions, divided by its mean over the channels, rescales that channel; x + gamma * (x * N) + beta.
    gamma = beta = 0 at init, so the layer starts as the identity. The same computation as the published
    channels-last code (facebookresearch/ConvNeXt-V2, models/utils.py), with the norm in float32. The norm spans
    the whole map, so each output depends on the whole image, as with attention."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = x.float().norm(p=2, dim=(2, 3), keepdim=True)
        nx = (gx / (gx.mean(dim=1, keepdim=True) + self.eps)).to(x.dtype)
        return x + self.gamma.to(x.dtype)[:, None, None] * (x * nx) + self.beta.to(x.dtype)[:, None, None]


class ConvNeXtBlock(nn.Module):
    """depthwise kxk -> LayerNorm2d -> 1x1 expand -> GELU [-> GRN] -> 1x1 project, layer-scaled residual.

    grn=True adds ConvNeXt V2's GRN on the expanded features (its only architectural change to the block; V2 also
    drops LayerScale, which is kept here so that the option changes one thing)."""

    def __init__(self, channels: int, expansion: float = 4.0, kernel: int = 7, layer_scale: float = 1e-6,
                 cond_dim: int | None = None, grn: bool = False):
        super().__init__()
        hidden = int(round(channels * expansion))
        self.dw = nn.Conv2d(channels, channels, kernel, padding=kernel // 2, groups=channels)
        self.norm = LayerNorm2d(channels, affine=cond_dim is None)
        self.film = FiLM(cond_dim, channels) if cond_dim else None
        self.pw1 = nn.Conv2d(channels, hidden, 1)
        self.grn = GRN(hidden) if grn else None
        self.pw2 = nn.Conv2d(hidden, channels, 1)
        self.gamma = nn.Parameter(torch.full((channels,), layer_scale))

    def forward(self, x: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm(self.dw(x))
        if self.film is not None and w is not None:
            h = self.film(h, w)
        h = F.gelu(self.pw1(h))
        if self.grn is not None:
            h = self.grn(h)
        h = self.pw2(h)
        return x + self.gamma[:, None, None].to(h.dtype) * h


class ResidualDown(nn.Module):
    """PixelUnshuffle -> 1x1 conv, plus a parameter-free space-to-channel shortcut (DC-AE)."""

    def __init__(self, cin: int, cout: int, factor: int = 2):
        super().__init__()
        self.factor = factor
        unshuffled = cin * factor * factor
        assert unshuffled % cout == 0, f"{unshuffled} channels not divisible by {cout}"
        self.group = unshuffled // cout
        self.cout = cout
        self.proj = nn.Conv2d(unshuffled, cout, 1)
        nn.init.xavier_uniform_(self.proj.weight, gain=0.5)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = F.pixel_unshuffle(x, self.factor)
        b, _, h, w = u.shape
        shortcut = u.view(b, self.cout, self.group, h, w).mean(dim=2)
        return self.proj(u) + shortcut


class ResidualUp(nn.Module):
    """1x1 conv -> PixelShuffle, plus a channel-duplication + PixelShuffle shortcut (DC-AE)."""

    def __init__(self, cin: int, cout: int, factor: int = 2):
        super().__init__()
        self.factor = factor
        expanded = cout * factor * factor
        assert expanded % cin == 0, f"{expanded} channels not divisible by {cin}"
        self.repeats = expanded // cin
        self.proj = nn.Conv2d(cin, expanded, 1)
        nn.init.xavier_uniform_(self.proj.weight, gain=0.5)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x.repeat_interleave(self.repeats, dim=1)
        return F.pixel_shuffle(self.proj(x) + shortcut, self.factor)


class ResizeUp(nn.Module):
    """Nearest-neighbour up-sampling -> 3x3 conv, plus a parameter-free shortcut (channel-group mean of the
    up-sampled map, or channel repeat when widening).

    ResidualUp (1x1 conv + pixel shuffle) computes each output pixel of a 2x2 block with its own weights from one
    input pixel, so its output has a 2x2-periodic pattern that the next layers must learn to cancel; stacked,
    the pattern has the period of a latent cell. Here every output pixel uses the same kernel, so a spatially
    constant input gives a constant output away from the borders (resize-convolution; Odena et al.,
    "Deconvolution and Checkerboard Artifacts", Distill 2016). The latent-diffusion VAE decoder up-samples the
    same way (nearest x2, then a 3x3 conv). Cost: a 3x3 conv at the output resolution, ~9x the 1x1 projection.
    """

    def __init__(self, cin: int, cout: int, factor: int = 2):
        super().__init__()
        assert cin % cout == 0 or cout % cin == 0, f"{cin} -> {cout}: one width must divide the other"
        self.factor, self.cin, self.cout = factor, cin, cout
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        nn.init.xavier_uniform_(self.conv.weight, gain=0.5)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = F.interpolate(x, scale_factor=self.factor, mode="nearest")
        b, _, h, w = u.shape
        if self.cin >= self.cout:
            shortcut = u.view(b, self.cout, self.cin // self.cout, h, w).mean(dim=2)
        else:
            shortcut = u.repeat_interleave(self.cout // self.cin, dim=1)
        return self.conv(u) + shortcut
