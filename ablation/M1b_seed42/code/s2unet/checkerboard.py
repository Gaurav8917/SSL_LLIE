"""
GAP-M1: leak-free multi-view sampling (Neighbor2Neighbor-style) for S2UNet.

S2UNet builds its auxiliary view by gamma correction, I_n = I_l ** 0.8
(degradation.gamma_correct, Eq. 8).  That map is deterministic, so the real
sensor noise of I_l is copied into I_n and the "noise-to-noise" objective can
only remove the *synthetic* Poisson noise.

This module replaces it by sub-sampling each 2x2 pixel cell of the input into
three views that carry (approximately) independent noise but the same scene:

    view 0, view 1 : inputs of the two illumination branches
    view 2         : TARGET.  It never enters any data-fidelity step.

No averaging is done, so every view keeps the per-pixel noise statistics of the
full-resolution image (averaging two pixels would halve the variance and create
a train/test noise mismatch).  Which of the four pixels goes to which view is
re-drawn at random for every cell and every call.

Caveat (measured on LOL): sRGB noise is mildly correlated between neighbouring
pixels, so the views are only approximately independent.  The Neighbor2Neighbor
regulariser (losses.py, `n2n_reg_weight`) compensates for the signal difference
between views, not for correlated noise.

pixel_unshuffle channel layout (important, a previous version got this wrong):
    out[b, c*4 + (i*2 + j), y, x] = in[b, c, 2y + i, 2x + j]
i.e. channel-major.  The tensor is therefore viewed as (B, C, 4, h, w).
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _cells(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, C, 4, H/2, W/2); axis 2 is i*2 + j in the 2x2 cell."""
    b, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError("H and W must be even; pad first (see pad_even).")
    return F.pixel_unshuffle(x, 2).view(b, c, 4, h // 2, w // 2)


def pad_even(x: torch.Tensor) -> torch.Tensor:
    """Reflect-pad H and W up to the next even size."""
    h, w = x.shape[-2:]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="reflect")
    return x


def n2n_sample3(x: torch.Tensor, generator: Optional[torch.Generator] = None
                ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                           torch.Tensor]:
    """Draw three distinct pixels of every 2x2 cell as three half-res views.

    Args:
        x: (B, C, H, W), H and W even.
    Returns:
        (v0, v1, v2): each (B, C, H/2, W/2).
        order: (B, 3, H/2, W/2) long, the cell index (0..3) used for each view,
            needed to sub-sample a full-resolution map with the same masks.
    """
    u = _cells(x)
    b, c, _, h, w = u.shape
    order = torch.rand(b, 4, h, w, device=x.device, generator=generator)
    order = order.argsort(dim=1)[:, :3]                      # (B, 3, h, w)
    idx = order.unsqueeze(1).expand(b, c, 3, h, w)
    picked = torch.gather(u, 2, idx)                          # (B, C, 3, h, w)
    return (picked[:, :, 0], picked[:, :, 1], picked[:, :, 2]), order


def n2n_subsample(x: torch.Tensor, order: torch.Tensor, which: int
                  ) -> torch.Tensor:
    """Sub-sample a full-res map with the masks of view `which` of n2n_sample3."""
    u = _cells(x)
    b, c, _, h, w = u.shape
    idx = order[:, which:which + 1].unsqueeze(1).expand(b, c, 1, h, w)
    return torch.gather(u, 2, idx).squeeze(2)


def checkerboard_split(x: torch.Tensor):
    """Deterministic diagonal-average split (kept for comparison only).

    even = mean of the (0,0),(1,1) pixels, odd = mean of (0,1),(1,0).  Both
    views are centred on the cell centre.  NOT used by the model: averaging
    halves the noise variance of each view.
    """
    u = _cells(x)
    return (u[:, :, 0] + u[:, :, 3]) / 2.0, (u[:, :, 1] + u[:, :, 2]) / 2.0


def upsample_to(x_half: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Bilinearly resize a half-resolution map back to (h, w)."""
    return F.interpolate(x_half, size=(h, w), mode="bilinear",
                         align_corners=False)
