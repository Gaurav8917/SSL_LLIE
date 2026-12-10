"""
Proximal networks of the unfolding module.

Paper: Sec. III-E1 / III-E2 and Fig. 4.

Both networks realise the prox(.) operator of Eq. (7) and both learn their
prior in a residual manner.
"""

import torch
import torch.nn as nn

from .attention import (ReflectanceChannelAttention,
                        ReflectanceSpatialAttention)


class ReflectanceProx(nn.Module):
    """R-Prox.  Paper Sec. III-E1, Fig. 4(a).

    Paper, verbatim:
        "this network consists of five convolution layers (each of the first
         four layers includes a 3x3 convolution and a LReLU activation
         function, while the last layer consists of a 1x1 convolution and a
         residual connection operation to the input, followed by a ReLU
         activation function).  Channel and spatial attention modules [53] are
         used after the first and second convolution layers."

    Fig. 4(a) labels the first block "Conv3-LReLU with CA" and the second
    "Conv3-LReLU with SA", so the channel attention follows convolution 1 and
    the spatial attention follows convolution 2:

        R'  -> Conv3 + LReLU -> CA
            -> Conv3 + LReLU -> SA
            -> Conv3 + LReLU
            -> Conv3 + LReLU
            -> Conv1x1  -> (+ R')  -> ReLU  -> R
    """

    def __init__(self, image_channels: int = 3, base_channels: int = 32,
                 reduction: int = 4, spatial_kernel: int = 7,
                 leaky_slope: float = 0.01, gain_cond: bool = False,
                 curve_iters: int = 0, prior_ch: int = 0):
        super().__init__()
        c = base_channels
        act = lambda: nn.LeakyReLU(leaky_slope, inplace=True)

        self.conv1 = nn.Sequential(nn.Conv2d(image_channels, c, 3, padding=1), act())
        # Ablation A4 (NOT IN PAPER): noise-gain conditioning.  A 3x3 conv of a one-channel
        # gain map, added to the features after conv1.  Zero-initialised (tag is_last_conv),
        # so the network starts identical to the paper's R-Prox.
        self.gain_conv = None
        if gain_cond:
            self.gain_conv = nn.Conv2d(1, c, 3, padding=1)
            self.gain_conv.is_last_conv = True
        # Ablation A6 (NOT IN PAPER): Multinex colour-prior maps (prior_ch channels), lifted by a
        # 1x1 conv and added after conv1.  Zero-initialised, so the network starts identical.
        self.prior_conv = None
        if prior_ch > 0:
            self.prior_conv = nn.Conv2d(prior_ch, c, 1)
            self.prior_conv.is_last_conv = True
        self.channel_attn = ReflectanceChannelAttention(
            c, reduction=reduction, leaky_slope=leaky_slope)

        self.conv2 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), act())
        self.spatial_attn = ReflectanceSpatialAttention(
            kernel_size=spatial_kernel)

        self.conv3 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), act())
        self.conv4 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), act())
        self.conv5 = nn.Conv2d(c, image_channels, 1)
        # Final convolution of the residual branch; see S2UNet._init_weights.
        self.conv5.is_last_conv = True

        self.out_act = nn.ReLU(inplace=True)

        # Ablation A5 (NOT IN PAPER): pixel-wise curve estimation.  A 1x1 conv on the
        # R-Prox features predicts one alpha map per colour channel and per iteration,
        # alpha in (-1, 1); the Zero-DCE curve  x + alpha * x * (1 - x)  is applied
        # `curve_iters` times.  Only the CHANGE the curve makes is added to the output, and
        # the conv is zero-initialised, so the network starts identical to the paper's R-Prox.
        self.curve_iters = curve_iters
        self.curve_conv = None
        if curve_iters > 0:
            self.curve_conv = nn.Conv2d(c, image_channels * curve_iters, 1)
            self.curve_conv.is_last_conv = True

    def forward(self, r: torch.Tensor, gain=None, prior=None) -> torch.Tensor:
        x = self.conv1(r)
        if self.gain_conv is not None and gain is not None:
            x = x + self.gain_conv(gain)
        if self.prior_conv is not None and prior is not None:
            x = x + self.prior_conv(prior)
        x = self.channel_attn(x)
        x = self.spatial_attn(self.conv2(x))
        x = self.conv4(self.conv3(x))
        out = self.out_act(self.conv5(x) + r)
        if self.curve_conv is not None:
            alpha = torch.tanh(self.curve_conv(x))
            a = alpha.chunk(self.curve_iters, dim=1)
            base = torch.clamp(out, 0.0, 1.0)
            cur = base
            for k in range(self.curve_iters):
                cur = cur + a[k] * cur * (1.0 - cur)
            out = out + (cur - base)
        return out


class _IllumResidualBlock(nn.Module):
    """One residual block of the illumination proximal network, Fig. 4(b).

    Paper, verbatim:
        "Each residual block consists of two 5x5 convolution layers ...
         An LReLU/ReLU activation function is used after the first/second
         convolution layer.  Additionally, a residual connection operation to
         the input is added to the second convolution layer."
    """

    def __init__(self, illum_channels: int, base_channels: int,
                 kernel_size: int = 5, leaky_slope: float = 0.01,
                 global_ctx: bool = False, prior_ch: int = 0):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv2d(illum_channels, base_channels, kernel_size, padding=pad)
        self.act1 = nn.LeakyReLU(leaky_slope, inplace=True)
        self.conv2 = nn.Conv2d(base_channels, illum_channels, kernel_size, padding=pad)
        # Final convolution of the residual branch; see S2UNet._init_weights.
        self.conv2.is_last_conv = True
        self.act2 = nn.ReLU(inplace=True)

        # Ablation A5 (NOT IN PAPER): global context.  Channel gate from the mean of the
        # hidden features over the WHOLE image: h * (1 + tanh(fc(mean(h)))).  fc is
        # zero-initialised, so the block starts identical to the paper's.
        self.global_fc = None
        if global_ctx:
            self.global_fc = nn.Conv2d(base_channels, base_channels, 1)
            self.global_fc.is_last_conv = True

        # Ablation A6 (NOT IN PAPER): Multinex luminance-prior maps, 1x1 conv added to the
        # first convolution's output.  Zero-initialised, so the block starts identical.
        self.prior_conv = None
        if prior_ch > 0:
            self.prior_conv = nn.Conv2d(prior_ch, base_channels, 1)
            self.prior_conv.is_last_conv = True

    def forward(self, x: torch.Tensor, prior=None) -> torch.Tensor:
        z = self.conv1(x)
        if self.prior_conv is not None and prior is not None:
            z = z + self.prior_conv(prior)
        h = self.act1(z)
        if self.global_fc is not None:
            g = self.global_fc(h.mean(dim=(2, 3), keepdim=True))
            h = h * (1.0 + torch.tanh(g))
        out = self.conv2(h)
        return self.act2(out + x)


class IlluminationProx(nn.Module):
    """L-Prox.  Paper Sec. III-E2, Fig. 4(b).

    "the illumination proximal network employs two cascaded residual blocks".

    L_l-Prox and L_n-Prox have the same structure but are separate modules with
    separate weights: Fig. 2 marks only the two ID modules with "Share
    weights", and only separate illumination proximal networks reproduce the
    parameter count of Table VI (see EXPLANATION.txt section 6.1).
    """

    def __init__(self, illum_channels: int = 1, base_channels: int = 32,
                 num_blocks: int = 2, kernel_size: int = 5,
                 leaky_slope: float = 0.01, global_ctx: bool = False,
                 prior_ch: int = 0):
        super().__init__()
        self.blocks = nn.Sequential(*[
            _IllumResidualBlock(illum_channels, base_channels,
                                kernel_size, leaky_slope,
                                global_ctx=(global_ctx and i == 0),
                                prior_ch=(prior_ch if i == 0 else 0))
            for i in range(num_blocks)
        ])

    def forward(self, l: torch.Tensor, prior=None) -> torch.Tensor:
        for i, block in enumerate(self.blocks):
            l = block(l, prior if i == 0 else None)
        return l
