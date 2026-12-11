"""Losses of the Phase 5 decomposition (v4 sections 1 and 4).

Targets are always the ORIGINAL image I, never I + n. V1 = I + n1 and V2 = I + n2 are what the network sees.
Weights are interim (v4 gives none); see config.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _ABLATION  # noqa: F401
from s2unet.degradation import poisson_sample  # noqa: E402

from .config import Phase5Config


def make_views(image: torch.Tensor, cfg: Phase5Config):
    """V1 = I + n1, V2 = I + n2: two independent Poisson re-noisings (S2UNet Eq. 9, s = 1000).

    With probability clean_view_prob per image a view is left clean (ablation D8-t)."""
    def one():
        v = poisson_sample(image, cfg.poisson_scale, cfg.clamp_noisy)
        if cfg.clean_view_prob > 0:
            keep_clean = (torch.rand(image.shape[0], 1, 1, 1, device=image.device) < cfg.clean_view_prob)
            v = torch.where(keep_clean, image, v)
        return v
    return one(), one()


def noise_weight(R: torch.Tensor, L: torch.Tensor, cfg: Phase5Config) -> torch.Tensor:
    """TV weight, detached (sg = stop-gradient), per image divided by its mean over x and c (v4 section 4).

    detached_per_channel (v4 default): w_c = sqrt(a sg(R_c) sg(L) + b) / (sg(L) + eps)
    unit_reflectance (ablation)      : w   = sqrt(a sg(L) + b) / sg(L)                (R_c taken as 1, as written in v4)
    one_minus_L (ablation)           : w   = (1 - sg(L))^kappa
    uniform (ablation)               : w   = 1
    """
    R, L = R.detach().clamp(min=0.0), L.detach()
    if cfg.tv_weight == "detached_per_channel":
        w = torch.sqrt(cfg.tv_a * R * L + cfg.tv_b) / (L + cfg.tv_eps)
    elif cfg.tv_weight == "unit_reflectance":
        w = (torch.sqrt(cfg.tv_a * L + cfg.tv_b) / L).expand_as(R)      # literal v4; L >= eps_L > 0 after the projection
    elif cfg.tv_weight == "one_minus_L":
        w = ((1.0 - L).clamp(min=0.0) ** cfg.tv_kappa).expand_as(R)
    elif cfg.tv_weight == "uniform":
        w = torch.ones_like(R)
    else:
        raise ValueError(f"unknown tv_weight: {cfg.tv_weight!r}")
    return w / w.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12)


def weighted_tv(R: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """mean over x and c of w_c(x) (|dR_c/dx| + |dR_c/dy|), as written in v4 section 4.
    Discretisation (not in v4): forward differences, zero in the last column / row, so every pixel x has one weight w_c(x)."""
    dx = torch.zeros_like(R)
    dy = torch.zeros_like(R)
    dx[..., :, :-1] = (R[..., :, 1:] - R[..., :, :-1]).abs()
    dy[..., :-1, :] = (R[..., 1:, :] - R[..., :-1, :]).abs()
    return (w * (dx + dy)).mean()


class Phase5Loss(nn.Module):
    def __init__(self, cfg: Phase5Config):
        super().__init__()
        self.cfg = cfg

    def forward(self, out1, out2, target):
        """out1, out2: Phase5Net outputs for V1, V2. target: the original I."""
        cfg = self.cfg
        states = range(len(out1["states"])) if cfg.rec_all_states else [len(out1["states"]) - 1]
        rec = 0.0
        for out in (out1, out2):
            terms = [F.l1_loss(out["states"][k][0] * out["states"][k][1], target) for k in states]
            rec = rec + sum(terms) / len(terms)
        rec = rec / 2.0                                                         # mean over the two views
        cons = F.l1_loss(out1["R"], out2["R"]) + F.l1_loss(out1["L"], out2["L"])   # two-view consistency
        tv = 0.5 * sum(weighted_tv(o["R"], noise_weight(o["R"], o["L"], cfg)) for o in (out1, out2))
        pen = 0.5 * sum(F.relu(o["R"] - 1.0).mean() for o in (out1, out2))
        total = cfg.w_rec * rec + cfg.w_cons * cons + cfg.w_tv * tv + cfg.w_pen * pen
        return {"L_total": total, "L_rec": rec.detach(), "L_cons": cons.detach(),
                "L_tv": tv.detach(), "L_pen": pen.detach(),
                **{k: (0.5 * (out1[k] + out2[k])).detach() for k in
                   ("clip_R_lo", "clip_R_hi", "clip_L_lo", "clip_L_hi", "clip_R_start", "clip_L_start")}}
