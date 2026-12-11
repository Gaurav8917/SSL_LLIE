"""Analytic start (R_init, L_init) with R_init * L_init = I.

v4 section 2 needs an analytic pair (R_init, L_init) from v3 section 1 ("three-filter, equal-weight
initialisation" with R floor / R_max). v3 was not available, so:

  interim_maxrgb : L_init = clamp(max(R, G, B), eps_L, 1),  R_init = clamp(I / L_init, 0, R_max).
                   This is the A7 'maxrgb' start already used in this repo.  INTERIM, NOT the v3 start.
  three_filter   : not implemented; raises until v3 section 1 is available.

Exactness: for I <= R_max, I / L_init <= R_max (L_init >= max channel, or = eps_L >= max channel when the
pixel is darker than eps_L, in both cases I / L_init <= 1, or <= I when L_init = 1), so the clamp on R does
nothing and R_init * L_init = I exactly (including R_init = 0 pixels and L_init = eps_L pixels).
"""
import torch


@torch.no_grad()
def analytic_start(x: torch.Tensor, name: str, eps_L: float, r_max: float):
    """x: (B, 3, H, W) -> (R_init (B,3,H,W), L_init (B,1,H,W))."""
    if name == "interim_maxrgb":
        x = x.clamp(min=0.0)
        l_init = x.amax(dim=1, keepdim=True).clamp(min=eps_L, max=1.0)
        r_init = (x / l_init).clamp(min=0.0, max=r_max)
        return r_init, l_init
    if name == "three_filter":
        raise NotImplementedError(
            "three_filter start (v3 section 1) is not implemented: v3 was not available. "
            "Use --init interim_maxrgb or add the v3 definition here.")
    raise ValueError(f"unknown init: {name!r}")
