"""Sets the weights w4 and w5 ONCE before training, from gradients at the start state, using only training images (no reference).
Rule for w4:  w4 = balance_ratio * w3 * |grad L3| / |grad L4|   (L2 norm of the gradient w.r.t. the corrections (dR, dL), at dR = dL = 0).
Rule for w5:  L5 is exactly 0 at the start state, so it is measured at R_start blurred with a Gaussian (sigma 1):
              w5 = w4 * |grad_R L4| / |grad_R L5|.
Route B: w_noise and w_bright by the same rule as w4:  w_x = balance_ratio * w3 * |grad L3| / |grad L_x|   (gradient w.r.t. the corrections (dR, dL)
of the pass that carries the rule, at dR = dL = 0, where the network returns the start state and R_ref = R_start of the image).
After this, all weights are fixed numbers (saved in config.json); nothing changes during training."""
import math

import torch
import torch.nn.functional as Fn

from .config import Config
from .losses import loss_consistency, loss_edge_keep, loss_R_smooth, raw_terms
from .model import project_st
from .prep import build_start
from .views import bright_copy, noisy_copy


def gaussian_blur(t: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur (radius ceil(3 sigma), replicate padding) of every channel of (N,C,H,W)."""
    r = int(math.ceil(3.0 * sigma))
    x = torch.arange(-r, r + 1, device=t.device, dtype=t.dtype)
    k = torch.exp(-x ** 2 / (2.0 * sigma ** 2))
    k = k / k.sum()
    n, c, h, w = t.shape
    t = Fn.pad(t.reshape(n * c, 1, h, w), (r, r, r, r), mode="replicate")
    t = Fn.conv2d(Fn.conv2d(t, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))
    return t.reshape(n, c, h, w)


def term_gradient_norms(image: torch.Tensor, cfg: Config) -> dict:
    """Gradient norm of each raw loss L1..L5 w.r.t. (dR, dL) at the exact start state, for one batch."""
    st = build_start(image, cfg)
    dR, dL = torch.zeros_like(st["R_start"]), torch.zeros_like(st["L_start"])
    dR.requires_grad_(True)
    dL.requires_grad_(True)
    out = {**st, "R": project_st(st["R_start"] + dR, 0.0, 1.0), "L": project_st(st["L_start"] + dL, 0.0, 1.0)}
    res = {}
    for k, v in raw_terms(out, image, cfg).items():
        gr, gl = torch.autograd.grad(v, (dR, dL), retain_graph=True, allow_unused=True)
        gr = torch.zeros_like(dR) if gr is None else gr
        gl = torch.zeros_like(dL) if gl is None else gl
        res[k] = float(torch.sqrt((gr ** 2).sum() + (gl ** 2).sum()))
    return res


def average_norms(images: torch.Tensor, cfg: Config, batch: int = 8) -> dict:
    """term_gradient_norms averaged over batches of `batch` images."""
    acc, n = {}, 0
    for i in range(0, images.shape[0], batch):
        for k, v in term_gradient_norms(images[i:i + batch], cfg).items():
            acc[k] = acc.get(k, 0.0) + v
        n += 1
    return {k: v / n for k, v in acc.items()}


def set_w4(images: torch.Tensor, cfg: Config, verbose: bool = True) -> float:
    """Calculate w4 from the start state of `images` (N,3,H,W), store it in cfg.w4 and return it."""
    g = average_norms(images, cfg)
    if not (g["L3"] > 0 and g["L4"] > 0):
        raise RuntimeError(f"cannot balance: gradient norms L3={g['L3']:.3e}, L4={g['L4']:.3e}")
    cfg.w4 = float(cfg.balance_ratio * cfg.w3 * g["L3"] / g["L4"])
    if verbose:
        print(f"[balance] raw |grad| at the start state: " + " ".join(f"{k}={v:.3e}" for k, v in g.items()))
        print(f"[balance] w4 = {cfg.w4:.4f} (fixed from now on)  w1={cfg.w1} w2={cfg.w2} w3={cfg.w3}")
    return cfg.w4


def set_w5(images: torch.Tensor, cfg: Config, sigma: float = 1.0, batch: int = 8, verbose: bool = True) -> float:
    """Calculate w5 (needs w4) so that w5*L5 and w4*L4 pull equally hard on a blurred R_start. Stores it in cfg.w5 and returns it."""
    if cfg.w4 is None:
        raise RuntimeError("set_w4 first: w5 is defined relative to w4")
    n4, n5, k = 0.0, 0.0, 0
    for i in range(0, images.shape[0], batch):
        st = build_start(images[i:i + batch], cfg)
        R = gaussian_blur(st["R_start"], sigma).detach().requires_grad_(True)     # a damaged state where L5 is not zero
        g4 = torch.autograd.grad(loss_R_smooth(R, cfg, st), R)[0]
        g5 = torch.autograd.grad(loss_edge_keep(R, cfg, st), R)[0]
        n4 += float(g4.norm())
        n5 += float(g5.norm())
        k += 1
    n4, n5 = n4 / k, n5 / k
    if not (n4 > 0 and n5 > 0):
        raise RuntimeError(f"cannot balance L5: gradient norms L4={n4:.3e}, L5={n5:.3e} at the blurred start")
    cfg.w5 = float(cfg.w4 * n4 / n5)
    if verbose:
        print(f"[balance] L5 at R_start blurred (sigma {sigma}): |grad L4|={n4:.3e} |grad L5|={n5:.3e} -> w5 = {cfg.w5:.4f} (fixed from now on)")
    return cfg.w5


def _consistency_gradient_norm(image: torch.Tensor, altered: torch.Tensor, cfg: Config) -> float:
    """|grad| of the consistency rule w.r.t. the corrections (dR, dL) of the altered copy, at the exact start state (R_ref = R_start of image)."""
    R_ref = build_start(image, cfg)["R_start"]
    st = build_start(altered, cfg)
    dR, dL = torch.zeros_like(st["R_start"]), torch.zeros_like(st["L_start"])
    dR.requires_grad_(True)
    dL.requires_grad_(True)                                       # dL does not enter the rule: its gradient is 0, kept for the same layout as L3
    R_view = project_st(st["R_start"] + dR, 0.0, 1.0)
    gr, gl = torch.autograd.grad(loss_consistency(R_view, R_ref), (dR, dL), allow_unused=True)
    gl = torch.zeros_like(dL) if gl is None else gl
    return float(torch.sqrt((gr ** 2).sum() + (gl ** 2).sum()))


def set_w_consistency(images: torch.Tensor, cfg: Config, batch: int = 8, verbose: bool = True) -> tuple:
    """Calculate w_noise and w_bright from the start state of `images` (N,3,H,W); store them in cfg and return them."""
    g3 = average_norms(images, cfg, batch)["L3"]
    nn_, nb, k = 0.0, 0.0, 0
    for i in range(0, images.shape[0], batch):
        im = images[i:i + batch]
        nn_ += _consistency_gradient_norm(im, noisy_copy(im, cfg), cfg)
        nb += _consistency_gradient_norm(im, bright_copy(im, cfg), cfg)
        k += 1
    nn_, nb = nn_ / k, nb / k
    if not (g3 > 0 and nn_ > 0 and nb > 0):
        raise RuntimeError(f"cannot balance: gradient norms L3={g3:.3e}, LN={nn_:.3e}, LB={nb:.3e}")
    cfg.w_noise = float(cfg.balance_ratio * cfg.w3 * g3 / nn_)
    cfg.w_bright = float(cfg.balance_ratio * cfg.w3 * g3 / nb)
    if verbose:
        print(f"[balance] |grad| at the start state: L3={g3:.3e} LN={nn_:.3e} LB={nb:.3e} -> w_noise = {cfg.w_noise:.4f}, w_bright = {cfg.w_bright:.4f} (fixed from now on)")
    return cfg.w_noise, cfg.w_bright
