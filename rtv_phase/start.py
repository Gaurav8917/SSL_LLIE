"""Brightness target and start state built from (J, L), and the one-time constants c, w4, w5.
J = clean reflectance x L = the clean dark image. L = RTV illumination."""
import math                                                                # pi and square root

import torch                                                               # tensors

from run1_phase.balance import gaussian_blur                               # blur used to set w5
from run1_phase.losses import loss_edge_keep, loss_R_smooth, raw_terms     # the five losses, unchanged
from run1_phase.model import project_st                                    # clamp that keeps gradients
from run1_phase.prep import immerkaer_sigma, max_rgb                       # noise level and max over RGB

from .config import Config                                                 # settings


def old_target(J, L, cfg: Config):   # helper
    """Baseline formula F = (2/pi) atan(psi L), psi larger for darker images."""
    m = max_rgb(J).mean(dim=(1, 2, 3), keepdim=True).clamp_min(cfg.eps_div)      # mean brightness of the image
    return (2.0 / math.pi) * torch.atan((cfg.psi_base + (1.0 - m) / m) * L)      # target brightness


def relative(L, cfg: Config):   # helper
    """L divided by the typical (geometric mean) brightness of its image."""
    a = L + cfg.target_eps                                                       # avoid log of zero
    return a / a.log().mean(dim=(1, 2, 3), keepdim=True).exp()                   # relative brightness


def target(J, L, cfg: Config):   # helper
    """F, the brightness each area should get."""
    if cfg.target == "old":                                                      # baseline formula
        return old_target(J, L, cfg)   # result
    if cfg.c_target is None:                                                     # c must be set first
        raise ValueError("c_target is not set: run set_c first")
    return (2.0 / math.pi) * torch.atan(cfg.c_target * relative(L, cfg))         # stable formula


@torch.no_grad()
def build_start(J, L, cfg: Config):   # helper
    """Returns everything the network and the losses need."""
    F = target(J, L, cfg)                                                        # target brightness
    R = (J / L.clamp_min(cfg.l_floor)).clamp(0.0, cfg.r_max)                     # clean reflectance
    B = (R * F).clamp(0.0, 1.0)                                                  # brightened start image
    L_start = (L / F.clamp_min(cfg.eps_div)).clamp(0.0, 1.0)                     # so that B x L_start = J
    L0 = max_rgb(J)                                                              # brightest channel of J
    sigma = immerkaer_sigma(L0)                                                  # noise level left in J
    gain_base = L.clamp_min(cfg.l_floor)                                         # brightening is F / L, so losses 4, 5 use L
    return {"F": F, "R_start": B, "L_start": L_start, "L0": gain_base, "sigma": sigma}  # names the losses expect


@torch.no_grad()
def set_c(pairs, cfg: Config):   # helper
    """pairs = list of (J, L) training images. Chooses c so that mean F equals the mean of the old formula."""
    ratios = [relative(L, cfg)[..., ::4, ::4].flatten().cpu() for _, L in pairs]     # every 4th pixel
    goal = sum(old_target(J, L, cfg).mean().item() for J, L in pairs) / len(pairs)   # average old brightness
    lo, hi = 0.01, 100.0                                                             # search range for c
    for _ in range(50):                                                              # bisection
        c = math.sqrt(lo * hi)                                                       # middle of the range
        mean_F = sum(((2.0 / math.pi) * torch.atan(c * r)).mean().item() for r in ratios) / len(ratios)  # brightness at c
        lo, hi = (c, hi) if mean_F < goal else (lo, c)                               # keep the half with the answer
    cfg.c_target = float(c)                                                          # fixed from now on
    return cfg.c_target   # result


def set_weights(pairs, cfg: Config, batch=8):   # helper
    """Sets w4 and w5 once from training images (same rule as run1_phase/balance.py). pairs = list of (J, L)."""
    groups = [(torch.cat([p[0] for p in pairs[i:i + batch]]), torch.cat([p[1] for p in pairs[i:i + batch]]))
              for i in range(0, len(pairs), batch)]                                      # batches of images
    n3 = n4 = 0.0                                                                        # gradient sizes of losses 3 and 4
    for J, L in groups:                                                                  # each batch
        st = build_start(J, L, cfg)                                                      # start state
        dR = torch.zeros_like(st["R_start"], requires_grad=True)                         # zero correction to the image
        dL = torch.zeros_like(st["L_start"], requires_grad=True)                         # zero correction to illumination
        out = {**st, "R": project_st(st["R_start"] + dR, 0.0, 1.0),                      # output equals the start
               "L": project_st(st["L_start"] + dL, 0.0, 1.0)}
        terms = raw_terms(out, J, cfg)                                                   # the five losses
        for name in ("L3", "L4"):                                                        # the two losses compared
            g = torch.autograd.grad(terms[name], (dR, dL), retain_graph=True, allow_unused=True)  # their pull
            size = math.sqrt(sum(float((x ** 2).sum()) for x in g if x is not None))     # length of the gradient
            n3, n4 = (n3 + size, n4) if name == "L3" else (n3, n4 + size)                # add up
    cfg.w4 = cfg.balance_ratio * cfg.w3 * n3 / n4                                        # loss 4 pulls like loss 3
    m4 = m5 = 0.0                                                                        # gradient sizes of losses 4 and 5
    for J, L in groups:                                                                  # each batch again
        st = build_start(J, L, cfg)                                                      # start state
        R = gaussian_blur(st["R_start"], 1.0).detach().requires_grad_(True)              # blurred, so edges are weaker
        m4 += float(torch.autograd.grad(loss_R_smooth(R, cfg, st), R)[0].norm())         # pull of loss 4
        m5 += float(torch.autograd.grad(loss_edge_keep(R, cfg, st), R)[0].norm())        # pull of loss 5
    cfg.w5 = cfg.w4 * m4 / m5                                                            # loss 5 pulls like loss 4
    return cfg.w4, cfg.w5   # result
