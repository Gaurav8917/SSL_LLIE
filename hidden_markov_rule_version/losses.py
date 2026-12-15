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
from .hmm import hmm_structure_posterior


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


def _tanh_tv(R, c, a=None):
    """mean( c * tanh(|dx R| / c) ) + mean( c * tanh(|dy R| / c) ); c (B,1,H,W) is averaged over the two pixels of each difference.
    For |d| << c this is the total variation (gradient 1); for |d| >> c the pull fades to 0, so strong edges are not flattened.
    a (B,1,H,W) in [0,1], optional: a per-pixel weight of every term (also averaged over the two pixels); None = 1 (the original form)."""
    cx = 0.5 * (c[..., :, 1:] + c[..., :, :-1])
    cy = 0.5 * (c[..., 1:, :] + c[..., :-1, :])
    dx = (R[..., :, 1:] - R[..., :, :-1]).abs()
    dy = (R[..., 1:, :] - R[..., :-1, :]).abs()
    tx, ty = cx * torch.tanh(dx / cx), cy * torch.tanh(dy / cy)
    if a is not None:
        tx = tx * 0.5 * (a[..., :, 1:] + a[..., :, :-1])
        ty = ty * 0.5 * (a[..., 1:, :] + a[..., :-1, :])
    return tx.mean() + ty.mean()


def structure_coherence(Y, floor, sigma=2.0):
    """Coherence of the structure tensor of the luma map Y (B,1,H,W), in [0, 1]. Reference-free; detached by the caller.
    gx, gy = central differences / 2; J = Gaussian(sigma) of [gx^2, gx gy; gx gy, gy^2];  coh = sqrt((Jxx - Jyy)^2 + 4 Jxy^2) / (Jxx + Jyy + floor^2).
    1 = one clear direction (edge, stripe), 0 = no preferred direction (noise) or gradient energy below the noise floor.
    `floor` (B,1,H,W) is the noise level in gradient units (here sigma_hat * F / L0 = the amplified noise, c / r_smooth_c): below it nothing is trusted."""
    from .model import gaussian_blur
    P = Fn.pad(Y, (1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (P[..., 1:-1, 2:] - P[..., 1:-1, :-2])
    gy = 0.5 * (P[..., 2:, 1:-1] - P[..., :-2, 1:-1])
    jxx, jyy, jxy = gaussian_blur(gx * gx, sigma), gaussian_blur(gy * gy, sigma), gaussian_blur(gx * gy, sigma)
    num = torch.sqrt(((jxx - jyy) ** 2 + 4.0 * jxy ** 2).clamp_min(0.0))
    return (num / (jxx + jyy + floor ** 2).clamp_min(1e-12)).clamp(0.0, 1.0)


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


def _split_smooth(R, c, luma="tanh", a=None):
    """Plain TV of the two chroma channels (B - Y, R - Y; mean over the two) + tanh_tv (luma="tanh") or Lorentzian TV (luma="lorentz") of the
    luma Y (0.299 R + 0.587 G + 0.114 B); weights 1 : 1."""
    Y = 0.299 * R[:, :1] + 0.587 * R[:, 1:2] + 0.114 * R[:, 2:3]
    C = torch.cat([R[:, 2:3] - Y, R[:, :1] - Y], dim=1)
    tv_c = (C[..., :, 1:] - C[..., :, :-1]).abs().mean() + (C[..., 1:, :] - C[..., :-1, :]).abs().mean()
    if luma == "lorentz":
        return tv_c + _lorentz_tv(Y, c)
    return tv_c + _tanh_tv(Y, c, a)


def hmm_posterior(cfg: Phase6Config, out: dict):
    """P(structure) (B,1,H,W) of the HMRF on the luma of R_start (detached); cached in `out` so Loss 4 and Loss 5 share one run."""
    if out is None or "R_start" not in out:
        raise ValueError("the hmm rule needs the start state (pass out=...)")
    if "hmm_q" not in out:
        Ys = (0.299 * out["R_start"][:, :1] + 0.587 * out["R_start"][:, 1:2] + 0.114 * out["R_start"][:, 2:3]).detach()
        noise = _amplified_noise_scale(cfg, out) / cfg.r_smooth_c
        out["hmm_q"], _ = hmm_structure_posterior(Ys, noise, cfg.hmm_beta, cfg.hmm_iters, cfg.hmm_em_iters, cfg.hmm_ratio_min)
    return out["hmm_q"]


def _edge_keep(Y, Ys, tau, M=None):
    """Loss 5 on luma maps (B,1,H,W): sum over M of relu(g(Ys) - g(Y)) / number of pixels in M, both directions together.
    g = |difference to the right / lower neighbour|; M = 1 where g(Ys) > tau (tau averaged over the two pixels of the difference).
    Only lost edge strength costs something; an edge that gets stronger costs nothing. Ys and tau carry no gradient."""
    num, den = 0.0, 0.0
    for sl_a, sl_b in ((((..., slice(None), slice(1, None)), (..., slice(None), slice(None, -1)))),
                       (((..., slice(1, None), slice(None)), (..., slice(None, -1), slice(None))))):
        gs = (Ys[sl_a] - Ys[sl_b]).abs()
        gy = (Y[sl_a] - Y[sl_b]).abs()
        t = 0.5 * (tau[sl_a] + tau[sl_b])
        m = (gs > t).float() if M is None else ((M[sl_a] + M[sl_b]) > 0).float()
        num = num + (m * torch.relu(gs - gy)).sum()                       # relu: gradient 0 at exact equality (R = R_start), so the start state is a rest point
        den = den + m.sum()
    return num / den.clamp_min(1.0)


def loss_edge_keep(R, cfg: Phase6Config, out: dict):
    if out is None or "R_start" not in out:
        raise ValueError("loss_edge_keep needs the start state (pass out=...)")
    tau = _amplified_noise_scale(cfg, out)
    luma = lambda x: 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    if cfg.edge_mask == "hmm":
        return _edge_keep(luma(R), luma(out["R_start"]).detach(), tau, M=(hmm_posterior(cfg, out) > 0.5).float())
    if cfg.edge_mask != "threshold":
        raise ValueError(f"unknown edge_mask {cfg.edge_mask!r} (use 'threshold' or 'hmm')")
    return _edge_keep(luma(R), luma(out["R_start"]).detach(), tau)


def loss_bright_keep(R, cfg: Phase6Config, out: dict):
    """Loss 6: per image (mean BT.601 luma of R - mean BT.601 luma of R_start)^2, averaged over the batch. R_start is detached.
    Exactly 0 and zero gradient at R = R_start (a rest point). Reference-free: it only holds the formula's exposure."""
    if out is None or "R_start" not in out:
        raise ValueError("loss_bright_keep needs the start state (pass out=...)")
    luma = lambda x: 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    d = luma(R).mean(dim=(1, 2, 3)) - luma(out["R_start"]).detach().mean(dim=(1, 2, 3))
    return (d ** 2).mean()


def loss_consist(R_noisy, R_clean):
    """Loss 7: mean | R(I + noise) - R(I) |, R(I) detached (the target). Not zero at the start state (the noise is in R_start of the noisy input)."""
    return (R_noisy - R_clean.detach()).abs().mean()


def loss_R_smooth(R, cfg: Phase6Config, out: dict = None):
    if cfg.smooth_gate not in ("none", "coherence", "hmm"):
        raise ValueError(f"unknown smooth_gate {cfg.smooth_gate!r} (use 'none', 'coherence' or 'hmm')")
    if cfg.smooth_gate != "none" and cfg.r_smooth != "split":
        raise ValueError("smooth_gate needs r_smooth='split'")
    if cfg.r_smooth == "tv":        # diagnostic: plain total variation, mean |dx R| + mean |dy R| over all channels (no weight, no normalisation)
        return (R[..., :, 1:] - R[..., :, :-1]).abs().mean() + (R[..., 1:, :] - R[..., :-1, :]).abs().mean()
    if cfg.r_smooth == "tanh_tv":   # c = r_smooth_c * sigma_hat * F / max(L0, eps): the input noise as the pipeline amplifies it (an approximation), detached
        return _tanh_tv(R, _amplified_noise_scale(cfg, out))
    if cfg.r_smooth == "split":     # chroma: plain TV; luma: tanh_tv with the same c
        c = _amplified_noise_scale(cfg, out)
        a = None
        if cfg.smooth_gate == "coherence":      # luma smoothing weight 1 - coherence of R_start (detached): less smoothing where the structure is coherent
            Ys = (0.299 * out["R_start"][:, :1] + 0.587 * out["R_start"][:, 1:2] + 0.114 * out["R_start"][:, 2:3]).detach()
            a = 1.0 - structure_coherence(Ys, c / cfg.r_smooth_c, cfg.gate_sigma).detach()
        if cfg.smooth_gate == "hmm":            # luma smoothing weight 1 - P(structure) of the HMRF (detached): less smoothing where the HMRF says structure
            a = 1.0 - hmm_posterior(cfg, out)
        return _split_smooth(R, c, a=a)
    if cfg.r_smooth == "split_lor":  # chroma: plain TV; luma: Lorentzian TV with the same c (weak force on tiny gradients)
        return _split_smooth(R, _amplified_noise_scale(cfg, out), luma="lorentz")
    if cfg.r_smooth != "xexp":
        raise ValueError(f"unknown r_smooth {cfg.r_smooth!r} (use 'xexp', 'tv', 'tanh_tv', 'split' or 'split_lor')")
    return xexp_smoothness(R, SimpleNamespace(tv_mean_k=cfg.tv_mean_k, tv_norm_k=cfg.tv_norm_k, tv_xexp_lambda=cfg.tv_xexp_lambda))


def raw_terms(out: dict, image: torch.Tensor, cfg: Phase6Config) -> dict:
    res = {"L1": loss_rec(out["R"], out["L"], image, cfg, out.get("sigma")), "L2": loss_anchor(out["R"], out["F"], cfg),
           "L3": loss_L_smooth(out["L"], out["R"], cfg), "L4": loss_R_smooth(out["R"], cfg, out)}
    if cfg.edge_keep:
        res["L5"] = loss_edge_keep(out["R"], cfg, out)
    if cfg.bright_keep:
        res["L6"] = loss_bright_keep(out["R"], cfg, out)
    if cfg.consist and "R_consist" in out:
        res["L7"] = loss_consist(out["R_consist"], out["R"])
    return res


def total_loss(out: dict, image: torch.Tensor, cfg: Phase6Config) -> dict:
    if cfg.w4 is None:
        raise ValueError("cfg.w4 is not set: run balance.set_w4(...) first (decision 8b), or pass --w4")
    raw = raw_terms(out, image, cfg)
    if cfg.edge_keep and cfg.w5 is None:
        raise ValueError("cfg.w5 is not set: run balance.set_w5(...) first, or pass --w5")
    if cfg.bright_keep and cfg.w6 is None:
        raise ValueError("cfg.w6 is not set: run balance.set_w6(...) first, or pass --w6")
    if cfg.consist and cfg.w7 is None:
        raise ValueError("cfg.w7 is not set: run balance.set_w7(...) first, or pass --w7")
    if cfg.consist and "R_consist" not in out:
        raise ValueError("cfg.consist is on: build `out` with model.forward_for_loss (it adds R_consist)")
    w = {"L1": cfg.w1, "L2": cfg.w2, "L3": cfg.w3, "L4": cfg.w4, "L5": cfg.w5, "L6": cfg.w6, "L7": cfg.w7}
    res = {"L_total": sum(w[k] * v for k, v in raw.items())}
    res.update({k: v.detach() for k, v in raw.items()})
    return res
