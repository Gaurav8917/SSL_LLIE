"""The five reference-free losses (all are means, so they do not depend on the image size).

L1  reconstruction   mean max(|R*L - I| - rec_tol * sigma_hat, 0)       errors inside the noise band cost nothing
L2  anchor           mean |max_c R - F|                                  brightness of R follows the target F
L3  L smoothness     mean |grad L| * exp(-theta * |grad R|)              L is smooth, except at edges of R
L4  R smoothness     plain TV of the 2 chroma channels + tanh-TV of luma   noise in R is smoothed, strong edges are spared
L5  edge keeping     mean relu(g(R_start) - g(R)) over strong edges      the network may not weaken the strong luma edges of R_start
Total = w1*L1 + w2*L2 + w3*L3 + w4*L4 + w5*L5   (w4 and w5 are set once by balance.py)."""
import torch
import torch.nn.functional as Fn

from .config import Config


def loss_rec(R, L, image, cfg: Config, sigma):
    """L1 with a noise tolerance: sigma (B,) is the Immerkaer estimate, in the intensity units of the image."""
    return ((R * L - image).abs() - cfg.rec_tol * sigma.view(-1, 1, 1, 1)).clamp_min(0.0).mean()


def loss_anchor(R, F, cfg: Config):
    """L2: the brightest channel of R, mean-filtered (cfg.anchor_blur pixels), should match the smooth target F.
    The filter lets the texture of R (which F does not have) stay; only the local brightness is anchored."""
    V = R.max(dim=1, keepdim=True)[0]
    k = cfg.anchor_blur
    if k > 1:
        V = Fn.avg_pool2d(V, k, 1, k // 2, count_include_pad=False)
    return (V - F).abs().mean()


def loss_L_smooth(L, R, cfg: Config):
    """L3: gradients of L, down-weighted where R (mean-filtered) has an edge."""
    Rs = Fn.avg_pool2d(R.detach() if cfg.detach_w3 else R, cfg.w3_mean_k, 1, cfg.w3_mean_k // 2, count_include_pad=False)
    gx = (Rs[..., :, 1:] - Rs[..., :, :-1]).abs().mean(dim=1, keepdim=True)
    gy = (Rs[..., 1:, :] - Rs[..., :-1, :]).abs().mean(dim=1, keepdim=True)
    lx = (L[..., :, 1:] - L[..., :, :-1]).abs()
    ly = (L[..., 1:, :] - L[..., :-1, :]).abs()
    return (lx * torch.exp(-cfg.theta * gx)).mean() + (ly * torch.exp(-cfg.theta * gy)).mean()


def amplified_noise_scale(cfg: Config, out: dict):
    """c = r_smooth_c * sigma_hat * F / L_s per pixel: the input noise as the brightening gain F / L_s amplifies it. Carries no gradient."""
    return (cfg.r_smooth_c * out["sigma"].view(-1, 1, 1, 1) * out["F"] / out["L_s"].clamp_min(cfg.eps_div)).detach().clamp_min(1e-6)


def _tanh_tv(R, c):
    """mean(c * tanh(|dR| / c)) over x and y differences. Small differences (noise, d << c) are penalised like TV;
    large differences (edges, d >> c) are penalised with a constant, so edges are not flattened."""
    cx = 0.5 * (c[..., :, 1:] + c[..., :, :-1])
    cy = 0.5 * (c[..., 1:, :] + c[..., :-1, :])
    dx = (R[..., :, 1:] - R[..., :, :-1]).abs()
    dy = (R[..., 1:, :] - R[..., :-1, :]).abs()
    return (cx * torch.tanh(dx / cx)).mean() + (cy * torch.tanh(dy / cy)).mean()


def loss_R_smooth(R, cfg: Config, out: dict):
    """L4: plain TV of the two chroma channels (B - Y, R - Y) + tanh-TV of the luma Y (weights 1 : 1)."""
    c = amplified_noise_scale(cfg, out)
    Y = 0.299 * R[:, :1] + 0.587 * R[:, 1:2] + 0.114 * R[:, 2:3]
    C = torch.cat([R[:, 2:3] - Y, R[:, :1] - Y], dim=1)
    tv_chroma = (C[..., :, 1:] - C[..., :, :-1]).abs().mean() + (C[..., 1:, :] - C[..., :-1, :]).abs().mean()
    return tv_chroma + _tanh_tv(Y, c)


def _edge_keep(Y, Ys, tau):
    """Over the pixels where the start-state luma gradient g(Ys) exceeds the noise band tau, average relu(g(Ys) - g(Y)).
    Only a LOST edge costs something; a stronger edge costs nothing. Exactly 0 at R = R_start."""
    num, den = 0.0, 0.0
    for sl_a, sl_b in ((((..., slice(None), slice(1, None)), (..., slice(None), slice(None, -1)))),   # x differences
                       (((..., slice(1, None), slice(None)), (..., slice(None, -1), slice(None))))):  # y differences
        gs = (Ys[sl_a] - Ys[sl_b]).abs()
        gy = (Y[sl_a] - Y[sl_b]).abs()
        t = 0.5 * (tau[sl_a] + tau[sl_b])
        m = (gs > t).float()                              # strong-edge mask
        num = num + (m * torch.relu(gs - gy)).sum()
        den = den + m.sum()
    return num / den.clamp_min(1.0)


def loss_edge_keep(R, cfg: Config, out: dict):
    """L5 on the luma of R against the (detached) luma of R_start."""
    tau = amplified_noise_scale(cfg, out)
    return _edge_keep(luma(R), luma(out["R_start"]).detach(), tau)


def luma(x):
    return 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def raw_terms(out: dict, image: torch.Tensor, cfg: Config) -> dict:
    """The five unweighted losses."""
    return {"L1": loss_rec(out["R"], out["L"], image, cfg, out["sigma"]), "L2": loss_anchor(out["R"], out["F"], cfg),
            "L3": loss_L_smooth(out["L"], out["R"], cfg), "L4": loss_R_smooth(out["R"], cfg, out),
            "L5": loss_edge_keep(out["R"], cfg, out)}


def total_loss(out: dict, image: torch.Tensor, cfg: Config) -> dict:
    """Weighted sum (key L_total) plus the five raw terms for the log. w4 and w5 must be set first (balance.py)."""
    if cfg.w4 is None or cfg.w5 is None:
        raise ValueError("w4 / w5 are not set: run balance.set_w4 and balance.set_w5 first")
    raw = raw_terms(out, image, cfg)
    w = {"L1": cfg.w1, "L2": cfg.w2, "L3": cfg.w3, "L4": cfg.w4, "L5": cfg.w5}
    res = {"L_total": sum(w[k] * v for k, v in raw.items())}
    res.update({k: v.detach() for k, v in raw.items()})
    return res
