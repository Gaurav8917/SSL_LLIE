"""
Initial Decomposition (ID) module.

Paper: Sec. III-D and Fig. 3.

The module maps one noisy observation to an initial reflectance / illumination
pair:

    [R_l0, L_l0] = G_ID(I_l,n)        [R_n0, L_n0] = G_ID(I_n,n)

Algorithm 1, line 3, applies the SAME G_ID to both images, and Fig. 2 marks the
two drawn ID blocks with "Share weights".  This file therefore defines a single
module that the caller runs twice.

Layer-by-layer, exactly as Fig. 3 draws it (colour legend of Fig. 3:
peach = Conv + LReLU, green = Conv + Sigmoid, light yellow = Conv + ReLU):

    I (3 ch)
      -> Conv3x3 + LReLU            -> 32 ch
      -> Conv3x3 + LReLU            -> 32 ch   = F        (annotated "32,H,W")
      -> simplified spatial-channel attention
      -> Conv3x3 + LReLU            -> 32 ch   = F'       (annotated "32,H,W")
      -> reflectance branch : Conv3x3 + LReLU -> Conv3x3 + ReLU  -> R0 (3 ch)
      -> illumination branch: Conv3x3 + LReLU -> Conv1x1 + ReLU  -> L0 (1 ch)
"""

import torch
import torch.nn as nn

from .attention import SimplifiedSpatialChannelAttention


class InitialDecomposition(nn.Module):
    def __init__(self, image_channels: int = 3, base_channels: int = 32,
                 illum_channels: int = 1, spatial_kernel: int = 7,
                 reduction: int = 4, leaky_slope: float = 0.01,
                 learn_illumination: bool = True):
        super().__init__()
        c = base_channels
        act = lambda: nn.LeakyReLU(leaky_slope, inplace=True)

        # Two 3x3 convolutions with LReLU producing the preliminary feature F.
        self.stem = nn.Sequential(
            nn.Conv2d(image_channels, c, 3, padding=1), act(),
            nn.Conv2d(c, c, 3, padding=1), act(),
        )

        # Simplified spatial-channel attention.
        self.attention = SimplifiedSpatialChannelAttention(
            channels=c, spatial_kernel=spatial_kernel,
            reduction=reduction, leaky_slope=leaky_slope,
        )

        # A further 3x3 convolution with LReLU giving the refined feature F'.
        self.refine = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), act(),
        )

        # Reflectance branch: two 3x3 convolutions, LReLU then ReLU.
        self.reflectance_head = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), act(),
            nn.Conv2d(c, image_channels, 3, padding=1), nn.ReLU(inplace=True),
        )

        # Illumination branch: 3x3 convolution with LReLU, then 1x1 with ReLU.
        # A7 (NOT IN PAPER): learn_illumination=False builds no head; the caller supplies an analytic L0.
        self.learn_illumination = learn_illumination
        if learn_illumination:
            self.illumination_head = nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1), act(),
                nn.Conv2d(c, illum_channels, 1), nn.ReLU(inplace=True),
            )

    def forward(self, image: torch.Tensor):
        """
        Args:
            image: noisy observation, (B, 3, H, W), values in [0, 1].
        Returns:
            reflectance:  (B, 3, H, W), non-negative.
            illumination: (B, 1, H, W), non-negative.
        """
        feat = self.stem(image)
        feat = self.attention(feat)
        feat = self.refine(feat)
        illum = self.illumination_head(feat) if self.learn_illumination else None
        return self.reflectance_head(feat), illum
