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
                 leaky_slope: float = 0.01):
        super().__init__()
        c = base_channels
        act = lambda: nn.LeakyReLU(leaky_slope, inplace=True)

        self.conv1 = nn.Sequential(nn.Conv2d(image_channels, c, 3, padding=1), act())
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

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(self.conv1(r))
        x = self.spatial_attn(self.conv2(x))
        x = self.conv4(self.conv3(x))
        x = self.conv5(x)
        return self.out_act(x + r)


class _IllumResidualBlock(nn.Module):
    """One residual block of the illumination proximal network, Fig. 4(b).

    Paper, verbatim:
        "Each residual block consists of two 5x5 convolution layers ...
         An LReLU/ReLU activation function is used after the first/second
         convolution layer.  Additionally, a residual connection operation to
         the input is added to the second convolution layer."
    """

    def __init__(self, illum_channels: int, base_channels: int,
                 kernel_size: int = 5, leaky_slope: float = 0.01):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv2d(illum_channels, base_channels, kernel_size, padding=pad)
        self.act1 = nn.LeakyReLU(leaky_slope, inplace=True)
        self.conv2 = nn.Conv2d(base_channels, illum_channels, kernel_size, padding=pad)
        # Final convolution of the residual branch; see S2UNet._init_weights.
        self.conv2.is_last_conv = True
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.act1(self.conv1(x)))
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
                 leaky_slope: float = 0.01):
        super().__init__()
        self.blocks = nn.Sequential(*[
            _IllumResidualBlock(illum_channels, base_channels,
                                kernel_size, leaky_slope)
            for _ in range(num_blocks)
        ])

    def forward(self, l: torch.Tensor) -> torch.Tensor:
        return self.blocks(l)
