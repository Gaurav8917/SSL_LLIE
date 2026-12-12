"""Helper maps for the network input (user's step 4): Multinex-style lightness / chroma maps and the ELLIE exposedness map.

Everything is analytic, computed from the network input view, and carries no gradient.
Formulas of the Multinex maps (BT.709 luma, max, lightness, L2 norm, Cb, Cr, r, g, S) are as I remember them from the
paper and the exact definitions of lightness and the colour-difference scales are INTERIM (the Multinex PDF is not
available). ELLIE (Dhara & Sen, TCSVT 2022): V = max(R,G,B); E^L = WLS-smoothed V; E^G = mean of E^L; beta = 1 - E^G;
M = log2(beta / (E^L + eps) + 1).  M > 1  <=>  E^L < beta: under-exposed.  The WLS settings are the interim ones of
config.py (the ELLIE paper's own values were not available).
"""
import math

import torch

from .filters import wls

N_HELPER = 10      # Y, max, lightness, L2, Cb, Cr, r, g, S, M


@torch.no_grad()
def ellie_map(v: torch.Tensor, cfg) -> torch.Tensor:
    """v: (B,1,H,W) in [0,1] (V channel, or L_T). Returns M (B,1,H,W), >= 0."""
    e_l = wls(v, cfg.wls_lambda, cfg.wls_alpha, cfg.wls_eps, cfg.wls_guide_offset, cfg.wls_iters)
    e_g = e_l.mean(dim=(1, 2, 3), keepdim=True)          # [interim reading] E^G = mean of E^L
    beta = (1.0 - e_g).clamp(min=0.0)
    return torch.log2(beta / (e_l.clamp(min=0.0) + cfg.ellie_eps) + 1.0)


@torch.no_grad()
def helper_maps(x: torch.Tensor, cfg) -> torch.Tensor:
    """x: (B,3,H,W) -> (B, N_HELPER, H, W)."""
    x = x.clamp(min=0.0)
    r_, g_, b_ = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_
    mx = x.amax(dim=1, keepdim=True)
    mn = x.amin(dim=1, keepdim=True)
    l2 = x.pow(2).sum(dim=1, keepdim=True).sqrt() / math.sqrt(3.0)
    f = torch.where(y > 0.008856, y.clamp(min=1e-8) ** (1.0 / 3.0), 7.787 * y + 16.0 / 116.0)
    lightness = (116.0 * f - 16.0) / 100.0               # CIE L* / 100 [interim reading of "lightness"]
    cb = (b_ - y) / 1.8556                               # BT.709 colour differences
    cr = (r_ - y) / 1.5748
    s = r_ + g_ + b_ + 1e-6
    sat = (mx - mn) / (mx + 1e-6)
    m = ellie_map(mx.clamp(max=1.0), cfg).clamp(max=4.0) / 4.0
    return torch.cat([y, mx, lightness, l2, cb, cr, r_ / s, g_ / s, sat, m], dim=1)
