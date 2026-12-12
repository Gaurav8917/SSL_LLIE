"""Losses of the Phase 5 decomposition (v4 sections 1 and 4).

Targets are always the ORIGINAL image I, never I + n. V1 = I + n1 and V2 = I + n2 are what the network sees.
Weights are interim (v4 gives none); see config.py.
"""
import math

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


def _omegas(T: int, cfg: Phase5Config):
    """Stage weights omega_k as in the S2UNet base code: omega_mid for k < T, omega_final for k = T."""
    return [cfg.omega_final if k == T - 1 else cfg.omega_mid for k in range(T)]


def white_patch_loss(out, target, cfg: Phase5Config):
    """v5 D2: L_wp = sum_k omega_k mean( (AP(L_k^v) - AP(max_c I))^2 ), AP = average pooling (kernel 32, stride 16).
    k = 1..T (the stages), I = the ORIGINAL image, L_k^v = illumination of stage k for view v.  [omega_k: the base-code
    stage weights, assumed to be the omega_k of the v5 text]"""
    ref = F.avg_pool2d(max_rgb(target), cfg.wp_kernel, cfg.wp_stride)
    states = out["states"][1:]
    loss = out["R"].new_zeros(())
    for omega, (_, L_k) in zip(_omegas(len(states), cfg), states):
        loss = loss + omega * torch.mean((F.avg_pool2d(L_k, cfg.wp_kernel, cfg.wp_stride) - ref) ** 2)
    return loss


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """G_sigma * x, separable, kernel radius ceil(3 sigma), reflect padding. [kernel size and padding are not in v5]"""
    r = int(math.ceil(3.0 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t ** 2) / (2.0 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def chroma_loss(R_T: torch.Tensor, image: torch.Tensor, cfg: Phase5Config) -> torch.Tensor:
    """v5 D8: L_chroma = sum_x m_c |rg(R_T^v) - rbar gbar(I)|_1 / (2 sum_x m_c), mean over the batch.
      rg(R)        = (R_r, R_g) / (R_r + R_g + R_b + 1e-6)
      rbar gbar(I) = (G*I_r, G*I_g) / (G*(I_r + I_g + I_b) + 1e-6)
      m_c          = 1 where G*sum_c I > chroma_min_sum and |grad(G * Y709(I))| < chroma_max_grad
    |grad| is taken as sqrt(dx^2 + dy^2) with forward differences, zero in the last row / column [not in v5].
    An image whose mask is empty contributes 0."""
    with torch.no_grad():
        Ib = gaussian_blur(image, cfg.chroma_sigma)
        s = Ib.sum(dim=1, keepdim=True)
        target = Ib[:, :2] / (s + 1e-6)
        Y = 0.2126 * image[:, 0:1] + 0.7152 * image[:, 1:2] + 0.0722 * image[:, 2:3]
        Yb = gaussian_blur(Y, cfg.chroma_sigma)
        dx = torch.zeros_like(Yb)
        dy = torch.zeros_like(Yb)
        dx[..., :, :-1] = Yb[..., :, 1:] - Yb[..., :, :-1]
        dy[..., :-1, :] = Yb[..., 1:, :] - Yb[..., :-1, :]
        grad = torch.sqrt(dx ** 2 + dy ** 2 + 1e-12)
        m = ((s > cfg.chroma_min_sum) & (grad < cfg.chroma_max_grad)).float()
    rg = R_T[:, :2] / (R_T.sum(dim=1, keepdim=True) + 1e-6)
    per_image = (m * (rg - target).abs().sum(dim=1, keepdim=True)).sum(dim=(1, 2, 3)) / \
        (2.0 * m.sum(dim=(1, 2, 3)).clamp(min=1.0))
    return per_image.mean()


def _local_norm(x: torch.Tensor, k: int) -> torch.Tensor:
    """N(.): local min-max normalisation over a k x k window, output in [0, 1]. [Interim: the paper does not define N in the
    main text.] Flat windows give 0."""
    pad = k // 2
    mx = F.max_pool2d(x, k, 1, pad)
    mn = -F.max_pool2d(-x, k, 1, pad)
    return (x - mn) / (mx - mn + 1e-2)     # eps 1e-2 [interim]: with 1e-6 near-flat windows gave gradients up to ~1e3


def xexp_smoothness(R: torch.Tensor, cfg: Phase5Config) -> torch.Tensor:
    """Paper Eq. 7-8 (Zhang et al. 2021): mean( x * exp(-lambda x) ),  x = W * N(|grad R|),  W = N(|grad G(R)|).
    G = mean filter. W carries no gradient (as in the paper). Applied to the horizontal and vertical gradients of every channel.
    Small x is pushed to 0 (noise, flat areas), x above 1/lambda is pushed up (details, edges are sharpened)."""
    if cfg.tv_mean_k % 2 == 0 or cfg.tv_norm_k % 2 == 0:
        raise ValueError("tv_mean_k and tv_norm_k must be odd")
    with torch.no_grad():
        Rs = F.avg_pool2d(R.detach(), cfg.tv_mean_k, 1, cfg.tv_mean_k // 2, count_include_pad=False)
        wx = _local_norm((Rs[..., :, 1:] - Rs[..., :, :-1]).abs(), cfg.tv_norm_k)
        wy = _local_norm((Rs[..., 1:, :] - Rs[..., :-1, :]).abs(), cfg.tv_norm_k)
    gx = _local_norm((R[..., :, 1:] - R[..., :, :-1]).abs(), cfg.tv_norm_k)
    gy = _local_norm((R[..., 1:, :] - R[..., :-1, :]).abs(), cfg.tv_norm_k)
    x, y = wx * gx, wy * gy
    lam = cfg.tv_xexp_lambda
    return torch.mean(x * torch.exp(-lam * x)) + torch.mean(y * torch.exp(-lam * y))


def dark_area_tv(out, cfg: Phase5Config):
    """v5 section 3.5 / D6: L_Rtv = sum_{k>=1} omega_k mean_{c,x}( wbar_c (|dx R_k,c| + |dy R_k,c|) ), with the noise weight
    w_c = sqrt(a sg(R_c) sg(L) + b) / (sg(L) + 1e-4), a = 1/s, b = (1/255)^2/12, normalised by its per-image mean.
    This is `noise_weight` (mode detached_per_channel) and `weighted_tv`, applied to every stage k = 1..T.
    With tv_form = "xexp" the paper's x*exp(-lambda x) smoothness (`xexp_smoothness`) replaces it (Version B)."""
    states = out["states"][1:]
    loss = out["R"].new_zeros(())
    for omega, (R_k, L_k) in zip(_omegas(len(states), cfg), states):
        if cfg.tv_form == "xexp":
            loss = loss + omega * xexp_smoothness(R_k, cfg)
        elif cfg.tv_form == "tv":
            loss = loss + omega * weighted_tv(R_k, noise_weight(R_k, L_k, cfg))
        else:
            raise ValueError(f"unknown tv_form: {cfg.tv_form!r}")
    return loss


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
        v5 = {}
        if cfg.w_wp > 0:
            wp = 0.5 * sum(white_patch_loss(o, target, cfg) for o in (out1, out2))
            total = total + cfg.w_wp * wp
            v5["L_wp"] = wp.detach()
        if cfg.w_chroma > 0:
            ch = 0.5 * sum(chroma_loss(o["R"], target, cfg) for o in (out1, out2))
            total = total + cfg.w_chroma * ch
            v5["L_chroma"] = ch.detach()
        if cfg.w_tvk > 0:
            tvk = 0.5 * sum(dark_area_tv(o, cfg) for o in (out1, out2))
            total = total + cfg.w_tvk * tvk
            v5["L_Rtv"] = tvk.detach()
        extra.update(v5)
        if out3 is not None and cfg.w_eq > 0:
            eq_R, eq_L, used = equivariance_loss(out1, out3, gain, cfg)
            total = total + cfg.w_eq * (eq_R + eq_L)
            extra.update({"L_eqR": eq_R.detach(), "L_eqL": eq_L.detach(), "eq_used": torch.tensor(used)})
        return {"L_total": total, "L_rec": rec.detach(), "L_cons": cons.detach(),
                "L_tv": tv.detach(), "L_pen": pen.detach(), **extra,
                **{k: (0.5 * (out1[k] + out2[k])).detach() for k in
                   ("clip_R_lo", "clip_R_hi", "clip_L_lo", "clip_L_hi", "clip_R_start", "clip_L_start")}}
