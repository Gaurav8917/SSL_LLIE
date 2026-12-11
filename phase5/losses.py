"""Losses of the Phase 5 decomposition (v4 sections 1 and 4).

Targets are always the ORIGINAL image I, never I + n. V1 = I + n1 and V2 = I + n2 are what the network sees.
Weights are interim (v4 gives none); see config.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _BASE  # noqa: F401
from s2unet.degradation import poisson_sample  # noqa: E402
from s2unet.losses import histogram_equalize, l1, max_rgb, spatial_gradients  # noqa: E402  (S2UNet base code)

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


def make_gain_view(image: torch.Tensor, cfg: Phase5Config):
    """V3 = I * G (v4 section 6, decision 4: darkening only; no re-noising by default).

    G is a smooth, single-channel, spatially varying gain in [gain_min, 1]. [interim] v4 takes G from v3 section 4.4."""
    b, _, h, w = image.shape
    grid = torch.rand(b, 1, cfg.gain_grid, cfg.gain_grid, device=image.device)
    G = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=True)
    G = cfg.gain_min + (1.0 - cfg.gain_min) * G
    return G, image * G


def equivariance_loss(out1, out3, G, cfg: Phase5Config):
    """v4 section 6, per image b, then mean over images:
      L_eq,R = sum_x sum_c m |R_c(V3) - sg(R_c(V1))| / (3 sum_x m)
      L_eq,L = sum_x m |L(V3) - G sg(L(V1))| / sum_x m
    m_eq [interim, v3 section 4.4 not available]: pixels where the target G*L(V1) is inside L's range, G*sg(L(V1)) >= eps_L.
    Images with fewer than eq_min_valid valid pixels are skipped (v4).  Returns (R term, L term, share of images used)."""
    R1, L1 = out1["R"].detach(), out1["L"].detach()
    R3, L3 = out3["R"], out3["L"]
    target_L = G * L1
    m = (target_L >= cfg.eps_L).float()                                   # (B,1,H,W)
    valid = m.sum(dim=(1, 2, 3))
    used = (valid / m[0].numel()) >= cfg.eq_min_valid
    if not used.any():
        z = R3.sum() * 0.0
        return z, z, 0.0
    eq_R = (m * (R3 - R1).abs()).sum(dim=(1, 2, 3)) / (3.0 * valid.clamp(min=1.0))
    eq_L = (m * (L3 - target_L).abs()).sum(dim=(1, 2, 3)) / valid.clamp(min=1.0)
    return eq_R[used].mean(), eq_L[used].mean(), used.float().mean().item()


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


def base_anchor_terms(out, target, he_target, cfg: Phase5Config):
    """The S2UNet anchor terms, computed with the base-code helpers (basepaper/s2unet/losses.py), on the original I.

      L_il (Eq. 17): l1(L_T - max_rgb(I))
      L_R entropy part (Eq. 15), stages k = 1..T: omega_k * l1(max_rgb(R_k) - HE(max_rgb(I)))
      L_s (Eq. 16), stages k = 1..T: mean(|dx L_k| exp(-theta sg|dx R_k|) + |dy L_k| exp(-theta sg|dy R_k|))
    Summed over the stages as in the base code (omega_k = 0.3 for k < T, 1 for k = T). The gradient part of Eq. 15 is NOT used:
    v4 section 4 replaces it by the noise-weighted TV.  Returns (L_il, L_entropy, L_s) before the weights."""
    states = out["states"][1:]                                              # stages 1..T (the start is exact, not learned)
    T = len(states)
    il = l1(out["L"] - max_rgb(target))
    ent = out["R"].new_zeros(())
    ls = out["R"].new_zeros(())
    for k, (R_k, L_k) in enumerate(states):
        omega = cfg.omega_final if k == T - 1 else cfg.omega_mid
        ent = ent + omega * l1(max_rgb(R_k) - he_target)
        rx, ry = spatial_gradients(R_k)
        lx, ly = spatial_gradients(L_k)
        wx = torch.exp(-cfg.theta * rx.abs().detach())
        wy = torch.exp(-cfg.theta * ry.abs().detach())
        ls = ls + torch.mean(lx.abs() * wx + ly.abs() * wy)
    return il, ent, ls


class Phase5Loss(nn.Module):
    def __init__(self, cfg: Phase5Config):
        super().__init__()
        self.cfg = cfg

    def forward(self, out1, out2, target, out3=None, gain=None):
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
        extra = {}
        he_target = histogram_equalize(max_rgb(target), cfg.he_bins)             # constant, as in the base code
        base = [base_anchor_terms(o, target, he_target, cfg) for o in (out1, out2)]
        il, ent, ls = (0.5 * (base[0][i] + base[1][i]) for i in range(3))
        total = total + cfg.w_il * il + cfg.lambda_entropy * ent + cfg.lambda_ls * ls
        extra.update({"L_il": il.detach(), "L_ent": ent.detach(), "L_ls": ls.detach()})
        if out3 is not None and cfg.w_eq > 0:
            eq_R, eq_L, used = equivariance_loss(out1, out3, gain, cfg)
            total = total + cfg.w_eq * (eq_R + eq_L)
            extra.update({"L_eqR": eq_R.detach(), "L_eqL": eq_L.detach(), "eq_used": torch.tensor(used)})
        return {"L_total": total, "L_rec": rec.detach(), "L_cons": cons.detach(),
                "L_tv": tv.detach(), "L_pen": pen.detach(), **extra,
                **{k: (0.5 * (out1[k] + out2[k])).detach() for k in
                   ("clip_R_lo", "clip_R_hi", "clip_L_lo", "clip_L_hi", "clip_R_start", "clip_L_start")}}
