"""
Ablation A6 (NOT IN PAPER): analytic prior maps from Multinex
(Brateanu et al., CVPR 2026, arXiv 2604.10359).

The maps are plain formulas of the RGB input: no learning, no labels, so they can
be used in a self-supervised model.  Definitions follow the paper's text
(Sec. on "analytic guidance stacks"); the authors' code was not available to me,
so these are written from the paper, not copied from the code.

    luminance stack (4 maps)  Rec.709 luma, max(R,G,B), HSL lightness, sqrt(R^2+G^2+B^2)
    colour stack    (5 maps)  Cb, Cr, r, g (chromaticity), saturation
"""

import torch

EPS = 1e-6
LUM_CH = 4
COL_CH = 5


def luminance_stack(x: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) -> (B,4,H,W)."""
    x = x.clamp(min=0.0)
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    mx = x.max(dim=1, keepdim=True)[0]
    mn = x.min(dim=1, keepdim=True)[0]
    y709 = 0.2126 * r + 0.7152 * g + 0.0722 * b
    light = 0.5 * (mx + mn)
    l2 = torch.sqrt(r * r + g * g + b * b + EPS)
    return torch.cat([y709, mx, light, l2], dim=1)


def colour_stack(x: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) -> (B,5,H,W)."""
    x = x.clamp(min=0.0)
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    mx = x.max(dim=1, keepdim=True)[0]
    mn = x.min(dim=1, keepdim=True)[0]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    s = r + g + b + EPS
    sat = (mx - mn) / (mx + EPS)
    return torch.cat([cb, cr, r / s, g / s, sat], dim=1)
