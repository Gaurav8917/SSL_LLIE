"""
Attention blocks used by S2UNet.

Two different attention designs appear in the method and they must not be
confused:

1. SimplifiedSpatialChannelAttention - the "simplified spatial-channel
   attention" of the ID module.  Paper: Sec. III-D and Fig. 3.
   (Official code: network/init_decom.py, class LightweightS2Attention.)
2. ReflectanceChannelAttention / ReflectanceSpatialAttention - the channel and
   spatial attention of the reflectance proximal network.  Paper: Sec. III-E1
   and Fig. 4(a), described there as the modules of CBAM (reference [53]).
   (Official code: network/reflection_prox.py, classes ChannelAttentionBlock
   and SpatialAttentionBlock.)

Both reduction ratios are 4.
"""

import torch
import torch.nn as nn


class SimplifiedSpatialChannelAttention(nn.Module):
    """Simplified spatial-channel attention of the ID module (Fig. 3).

    Paper, Sec. III-D, verbatim:
        "the spatial attention uses a 7x7 convolution layer with the Sigmoid
         activation function to produce spatial attention weights Ws, while the
         channel attention applies global average pooling followed by two 1x1
         convolution layers with LReLU and Sigmoid activation functions to
         generate channel attention weights Wc."

    Fig. 3 multiplies both weight maps into the feature map at one pixel-wise
    multiplication node:

        out = F * Wc * Ws        Wc: (B, C, 1, 1)     Ws: (B, 1, H, W)
    """

    def __init__(self, channels: int, spatial_kernel: int = 7,
                 reduction: int = 4, leaky_slope: float = 0.01):
        super().__init__()
        hidden = max(1, channels // reduction)

        # Channel branch: GAP -> Conv1x1 + LReLU -> Conv1x1 + Sigmoid.
        self.channel = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.LeakyReLU(leaky_slope, inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

        # Spatial branch: one 7x7 convolution C -> 1 followed by Sigmoid.
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=spatial_kernel,
                      padding=spatial_kernel // 2),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_c = self.channel(torch.mean(x, dim=(2, 3), keepdim=True))
        w_s = self.spatial(x)
        return x * w_c * w_s


class ReflectanceChannelAttention(nn.Module):
    """Channel attention inside R-Prox (Fig. 4a, "Conv3-LReLU with CA").

    The average-pooled and max-pooled channel descriptors are SUMMED first and
    the shared MLP is then applied once to that sum:

        y = sigmoid( W2 * LReLU( W1 * (avgpool(x) + maxpool(x)) ) )
        out = x * y
    """

    def __init__(self, channels: int, reduction: int = 4,
                 leaky_slope: float = 0.01):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.LeakyReLU(leaky_slope, inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[0], x.shape[1]
        pooled = (torch.mean(x, dim=(2, 3), keepdim=True)
                  + torch.amax(x, dim=(2, 3), keepdim=True))
        weight = self.fc(pooled.view(b, c)).view(b, c, 1, 1)
        return x * weight


class ReflectanceSpatialAttention(nn.Module):
    """Spatial attention inside R-Prox (Fig. 4a, "Conv3-LReLU with SA").

    Channel-wise average and max maps are concatenated and passed through one
    7x7 convolution followed by a sigmoid.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.amax(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
