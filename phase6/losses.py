"""The four losses of Phase 6 (all means, so they do not depend on the image size).

L1  reconstruction   mean | R * L - I |                                                    weight w1 = 1      [base]
L2  anchor           mean | max_c R - F(L_s) |, F(L_s) = HE of the smoothed max-RGB          weight w2 = 0.15   [base lambda_1]
L3  L smoothness     mean( |dx L| exp(-theta |dx Rs|) + |dy L| exp(-theta |dy Rs|) ), Rs = mean-filtered R,
                     the weight is detached if cfg.detach_w3                                 weight w3 = 0.1    [base lambda_3]
L4  R smoothness     phase5.losses.xexp_smoothness (paper form x * exp(-lambda x))           weight w4 (8b)
"""
from types import SimpleNamespace

import torch
import torch.nn.functional as Fn

from phase5.losses import xexp_smoothness

from .config import Phase6Config


def _robust_mean(e, cfg):
    """Mean of |e| (agreed design) or of the Charbonnier form sqrt(e^2 + eps^2) - eps (diagnostic switch)."""
    if cfg is None or cfg.rec_loss == "l1":
        return e.abs().mean()
    if cfg.rec_loss == "charbonnier":
        return (torch.sqrt(e * e + cfg.charb_eps ** 2) - cfg.charb_eps).mean()
    raise ValueError(f"unknown rec_loss {cfg.rec_loss!r}")


def loss_rec(R, L, image, cfg=None, sigma=None):
    """L1 of R*L - I. With cfg.rec_tol set, an error smaller than rec_tol * sigma_hat (per image, the Immerkaer estimate, same
    intensity scale as I) costs nothing: mean(max(|R*L - I| - rec_tol * sigma_hat, 0))."""
    if cfg is not None and cfg.rec_tol is not None:
        if sigma is None:
            raise ValueError("rec_tol needs the per-image noise estimate sigma (B,)")
        return ((R * L - image).abs() - cfg.rec_tol * sigma.view(-1, 1, 1, 1)).clamp_min(0.0).mean()
    return _robust_mean(R * L - image, cfg)


def loss_anchor(R, F, cfg=None):
    return _robust_mean(R.max(dim=1, keepdim=True)[0] - F, cfg)


def loss_L_smooth(L, R, cfg: Phase6Config):
    Rs = Fn.avg_pool2d(R.detach() if cfg.detach_w3 else R, cfg.w3_mean_k, 1, cfg.w3_mean_k // 2, count_include_pad=False)
    gx = (Rs[..., :, 1:] - Rs[..., :, :-1]).abs().mean(dim=1, keepdim=True)
    gy = (Rs[..., 1:, :] - Rs[..., :-1, :]).abs().mean(dim=1, keepdim=True)
    lx = (L[..., :, 1:] - L[..., :, :-1]).abs()
    ly = (L[..., 1:, :] - L[..., :-1, :]).abs()
    return (lx * torch.exp(-cfg.theta * gx)).mean() + (ly * torch.exp(-cfg.theta * gy)).mean()


def _tanh_tv(R, c):
    """mean( c * tanh(|dx R| / c) ) + mean( c * tanh(|dy R| / c) ); c (B,1,H,W) is averaged over the two pixels of each difference.
    For |d| << c this is the total variation (gradient 1); for |d| >> c the pull fades to 0, so strong edges are not flattened."""
    cx = 0.5 * (c[..., :, 1:] + c[..., :, :-1])
    cy = 0.5 * (c[..., 1:, :] + c[..., :-1, :])
    dx = (R[..., :, 1:] - R[..., :, :-1]).abs()
    dy = (R[..., 1:, :] - R[..., :-1, :]).abs()
    return (cx * torch.tanh(dx / cx)).mean() + (cy * torch.tanh(dy / cy)).mean()


def _lorentz_tv(R, c):
    """mean( c * log(1 + (|dx R| / c)^2) ) + the same for dy; c (B,1,H,W) is averaged over the two pixels of each difference.
    Force on a difference d (the derivative): 2 (d/c) / (1 + (d/c)^2). It is ~0 for d << c (tiny gradients are not pushed to zero),
    exactly 1 at d = c (the same maximum as TV and tanh-TV) and falls again for d >> c (strong edges are not flattened)."""
    cx = 0.5 * (c[..., :, 1:] + c[..., :, :-1])
    cy = 0.5 * (c[..., 1:, :] + c[..., :-1, :])
    dx = (R[..., :, 1:] - R[..., :, :-1]).abs()
    dy = (R[..., 1:, :] - R[..., :-1, :]).abs()
    return (cx * torch.log1p((dx / cx) ** 2)).mean() + (cy * torch.log1p((dy / cy) ** 2)).mean()


def _amplified_noise_scale(cfg: Phase6Config, out: dict):
    if out is None or any(k not in out for k in ("sigma", "F", "L0")):
        raise ValueError("this r_smooth form needs the start-state terms sigma, F, L0 (pass out=...)")
    return (cfg.r_smooth_c * out["sigma"].view(-1, 1, 1, 1) * out["F"] / out["L0"].clamp_min(cfg.eps_div)).detach().clamp_min(1e-6)


def _split_smooth(R, c, luma="tanh"):
    """Plain TV of the two chroma channels (B - Y, R - Y; mean over the two) + tanh_tv (luma="tanh") or Lorentzian TV (luma="lorentz") of the
    luma Y (0.299 R + 0.587 G + 0.114 B); weights 1 : 1."""
    Y = 0.299 * R[:, :1] + 0.587 * R[:, 1:2] + 0.114 * R[:, 2:3]
    C = torch.cat([R[:, 2:3] - Y, R[:, :1] - Y], dim=1)
    tv_c = (C[..., :, 1:] - C[..., :, :-1]).abs().mean() + (C[..., 1:, :] - C[..., :-1, :]).abs().mean()
    if luma == "lorentz":
        return tv_c + _lorentz_tv(Y, c)
    return tv_c + _tanh_tv(Y, c)


def loss_R_smooth(R, cfg: Phase6Config, out: dict = None):
    if cfg.r_smooth == "tv":        # diagnostic: plain total variation, mean |dx R| + mean |dy R| over all channels (no weight, no normalisation)
        return (R[..., :, 1:] - R[..., :, :-1]).abs().mean() + (R[..., 1:, :] - R[..., :-1, :]).abs().mean()
    if cfg.r_smooth == "tanh_tv":   # c = r_smooth_c * sigma_hat * F / max(L0, eps): the input noise as the pipeline amplifies it (an approximation), detached
        return _tanh_tv(R, _amplified_noise_scale(cfg, out))
    if cfg.r_smooth == "split":     # chroma: plain TV; luma: tanh_tv with the same c
        return _split_smooth(R, _amplified_noise_scale(cfg, out))
    if cfg.r_smooth == "split_lor":  # chroma: plain TV; luma: Lorentzian TV with the same c (weak force on tiny gradients)
        return _split_smooth(R, _amplified_noise_scale(cfg, out), luma="lorentz")
    if cfg.r_smooth != "xexp":
        raise ValueError(f"unknown r_smooth {cfg.r_smooth!r} (use 'xexp', 'tv', 'tanh_tv', 'split' or 'split_lor')")
    return xexp_smoothness(R, SimpleNamespace(tv_mean_k=cfg.tv_mean_k, tv_norm_k=cfg.tv_norm_k, tv_xexp_lambda=cfg.tv_xexp_lambda))


def raw_terms(out: dict, image: torch.Tensor, cfg: Phase6Config) -> dict:
    return {"L1": loss_rec(out["R"], out["L"], image, cfg, out.get("sigma")), "L2": loss_anchor(out["R"], out["F"], cfg),
            "L3": loss_L_smooth(out["L"], out["R"], cfg), "L4": loss_R_smooth(out["R"], cfg, out)}


def total_loss(out: dict, image: torch.Tensor, cfg: Phase6Config) -> dict:
    if cfg.w4 is None:
        raise ValueError("cfg.w4 is not set: run balance.set_w4(...) first (decision 8b), or pass --w4")
    raw = raw_terms(out, image, cfg)
    w = {"L1": cfg.w1, "L2": cfg.w2, "L3": cfg.w3, "L4": cfg.w4}
    res = {"L_total": sum(w[k] * v for k, v in raw.items())}
    res.update({k: v.detach() for k, v in raw.items()})
    return res
