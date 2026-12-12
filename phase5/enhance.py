"""C2: illumination-only enhancement (user's step 8, v4 sections 7 and 8).

Nothing here sends a gradient into the decomposition: R_T and L_T are detached on entry.

  H_0 = L,  H_1 = L^0.3,  H_2 = max((2/pi) arctan(psi L), L)  with psi = 10 + (1 - mean L)/mean L,
  H_3 = clamp(L * max(M, 1), L, 1)   [interim: v3 section 5 not available; M = ELLIE map of L_T],
  H_4 = Zero-DCE curve  x <- x + alpha x (1 - x), `le_iters` times, alpha(x) in (0,1) from the small network.
  prior pi (v4 section 7, table), H0 rule with g(x), floor 0.02;  w_k = softmax_k( z_k + lambda log pi_hat_k ).
  L_blend = 5-level Laplacian-pyramid fusion of H_k with Gaussian pyramids of w_k (saliency plan Eqs. 14-15);
  L_enh = min(1, max(L_blend + rho, L_T)), rho = 0.05 tanh(.);   output = clip(R_T * L_enh, 0, 1).
Interim (not in v4): the network, the pyramid kernel, H_3, the le_iters, the label-free loss (exposure + TV).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Phase5Config
from .filters import gaussian_smooth
from .maps import ellie_map

K_HYP = 5
_LAP = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)   # 3x3 discrete Laplacian


# ---------------------------------------------------------------- pyramids
def _binomial_blur(x):
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=x.device, dtype=x.dtype) / 16.0
    c = x.shape[1]
    x = F.pad(x, (2, 2, 2, 2), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, 5).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, 5, 1).repeat(c, 1, 1, 1), groups=c)


def _up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def gaussian_pyramid(x, levels):
    out = [x]
    for _ in range(levels - 1):
        x = _binomial_blur(x)[..., ::2, ::2]
        out.append(x)
    return out


def laplacian_pyramid(x, levels):
    g = gaussian_pyramid(x, levels)
    return [g[i] - _up(g[i + 1], g[i].shape[-2:]) for i in range(levels - 1)] + [g[-1]]


def collapse(pyr):
    x = pyr[-1]
    for lap in reversed(pyr[:-1]):
        x = _up(x, lap.shape[-2:]) + lap
    return x


def pyramid_fuse(h, w, levels=5):
    """h, w: (B,K,H,W). Q_l = sum_k Gauss_l(w_k) * Lap_l(h_k); result = collapse(Q)  -> (B,1,H,W)."""
    B, K, H, W = h.shape
    lap = laplacian_pyramid(h.reshape(B * K, 1, H, W), levels)
    gw = gaussian_pyramid(w.reshape(B * K, 1, H, W), levels)
    q = [(a * b).reshape(B, K, *a.shape[-2:]).sum(dim=1, keepdim=True) for a, b in zip(gw, lap)]
    return collapse(q)


# ---------------------------------------------------------------- hypotheses and prior
def hypotheses(L, M, alpha, cfg):
    """L, M, alpha: (B,1,H,W) -> (B,5,H,W), every H_k in [L, 1]."""
    im = L.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-3)
    psi = 10.0 + (1.0 - im) / im
    h1 = L.clamp(min=1e-6) ** 0.3
    h2 = torch.maximum((2.0 / math.pi) * torch.atan(psi * L), L)
    h3 = torch.minimum(torch.maximum(L * M.clamp(min=1.0), L), torch.ones_like(L))
    h4 = L
    for _ in range(cfg.le_iters):
        h4 = h4 + alpha * h4 * (1.0 - h4)
    return torch.cat([L, h1, h2, h3, h4], dim=1)


@torch.no_grad()
def prior(R, H, M, cfg):
    """v4 section 7. R: (B,3,H,W) detached, H: (B,5,H,W), M: (B,1,H,W)  ->  log pi_hat (B,5,H,W)."""
    B, K, h, w = H.shape
    cand = R.unsqueeze(1) * H.unsqueeze(2)                                           # (B,5,3,h,w)
    Y = 0.2126 * cand[:, :, 0] + 0.7152 * cand[:, :, 1] + 0.0722 * cand[:, :, 2]       # (B,5,h,w)
    Yf = Y.reshape(B * K, 1, h, w)
    wl = torch.exp(-((Yf - 0.5) ** 2) / (2.0 * cfg.wl_sigma ** 2))
    lap = F.conv2d(F.pad(Yf, (1, 1, 1, 1), mode="replicate"), _LAP.to(Yf))
    wc = gaussian_smooth(lap.abs(), cfg.wc_sigma)
    mu = Yf.mean(dim=(1, 2, 3), keepdim=True)
    ws = (gaussian_smooth(Yf, cfg.ws_sigma) - mu).abs()
    S = (wl * wc * ws).reshape(B, K, h, w)
    ssum = S.sum(dim=1, keepdim=True)
    pi = torch.where(ssum > 1e-8, S / ssum.clamp(min=1e-8), torch.full_like(S, 1.0 / K))
    g = torch.sigmoid((1.0 - M) / cfg.enh_gain_sigma)
    e0 = torch.zeros_like(pi)
    e0[:, 0] = 1.0
    pi = (1.0 - g) * pi + g * e0                                                       # H0 rule
    pi = pi.clamp(min=cfg.enh_floor)
    pi = pi / pi.sum(dim=1, keepdim=True)
    return pi.log()


# ---------------------------------------------------------------- the module
class Enhancer(nn.Module):
    def __init__(self, cfg: Phase5Config):
        super().__init__()
        self.cfg = cfg
        c = cfg.enh_channels
        self.net = nn.Sequential(nn.Conv2d(5, c, 3, padding=1), nn.LeakyReLU(cfg.leaky_slope, inplace=True),
                                 nn.Conv2d(c, c, 3, padding=1), nn.LeakyReLU(cfg.leaky_slope, inplace=True),
                                 nn.Conv2d(c, K_HYP + 2, 1))                           # 5 logits z_k, alpha, rho
        self.net[-1].is_last_conv = True                                               # zero-init: w = prior only at the start
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, R_T, L_T, lam: float):
        cfg = self.cfg
        R, L = R_T.detach(), L_T.detach()                                              # stop-gradient (v4 decision 5)
        with torch.no_grad():
            M = ellie_map(L, cfg)
        raw = self.net(torch.cat([L, R.clamp(0.0, 1.0), M.clamp(max=4.0) / 4.0], dim=1))
        z, alpha, rho = raw[:, :K_HYP], torch.sigmoid(raw[:, K_HYP:K_HYP + 1]), cfg.enh_rho * torch.tanh(raw[:, K_HYP + 1:])
        H = hypotheses(L, M, alpha, cfg)
        w = torch.softmax(z + lam * prior(R, H.detach(), M, cfg), dim=1)
        blend = pyramid_fuse(H, w, cfg.enh_levels)
        L_enh = torch.minimum(torch.maximum(blend + rho, L), torch.ones_like(L))
        img = (R * L_enh).clamp(0.0, 1.0)
        return {"L_enh": L_enh, "img": img, "w": w, "H": H}


def enhancer_loss(d, cfg: Phase5Config):
    """Label-free, INTERIM (v4 gives no C2 loss): exposure of the output towards a mid level on 16x16 patches
    (Zero-DCE style) plus total variation of L_enh. Returns dict with L_enh_total, L_exp, L_tvE."""
    img, L = d["img"], d["L_enh"]
    Y = 0.2126 * img[:, 0:1] + 0.7152 * img[:, 1:2] + 0.0722 * img[:, 2:3]
    exp = torch.mean((F.avg_pool2d(Y, cfg.enh_exp_patch) - cfg.enh_exp_target) ** 2)
    tv = torch.mean((L[..., :, 1:] - L[..., :, :-1]).abs()) + torch.mean((L[..., 1:, :] - L[..., :-1, :]).abs())
    total = cfg.w_enh_exp * exp + cfg.w_enh_tv * tv
    return {"L_enh_total": total, "L_exp": exp.detach(), "L_tvE": tv.detach()}
