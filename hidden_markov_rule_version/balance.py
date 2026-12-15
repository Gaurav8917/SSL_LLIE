"""Decision 8b: set the weight w4 of Loss 4 once, from gradients at the start state, and check that no term dominates.

Gradients are taken with respect to the two corrections (dR, dL) of the network output, at dR = dL = 0 (the start state).
  w4 = balance_ratio * w3 * |grad L3| / |grad L4|     (|.| = L2 norm of the gradient of the batch-mean loss, averaged over batches)
w1, w2, w3 stay at the base values (8a). After this w4 is a fixed number (saved in config.json); nothing is changed during training.
A second report uses a start state perturbed by noise of the estimated level (dR, dL ~ N(0, sigma_hat^2)): the L1 terms have a
gradient of constant size, so this shows how strong each term pulls on a state that is not exact.
"""
import torch

from .config import Phase6Config
from .losses import loss_bright_keep, loss_consist, loss_edge_keep, loss_R_smooth, raw_terms
from .model import gaussian_blur, project_st
from .prep import add_consist_noise, build_start

W_OF = lambda cfg: {"L1": cfg.w1, "L2": cfg.w2, "L3": cfg.w3, "L4": cfg.w4 if cfg.w4 is not None else 1.0,
                    "L5": cfg.w5 if cfg.w5 is not None else 1.0,
                    "L6": cfg.w6 if cfg.w6 is not None else 1.0,
                    "L7": cfg.w7 if cfg.w7 is not None else 1.0}


def term_gradient_norms(image: torch.Tensor, cfg: Phase6Config, perturb: bool = False, seed: int = 0) -> dict:
    """Raw (unweighted) gradient norms of L1..L4 w.r.t. (dR, dL), one batch."""
    st = build_start(image, cfg)
    g = torch.Generator(device="cpu").manual_seed(seed)
    if perturb:
        s = st["sigma"].view(-1, 1, 1, 1).cpu()
        dR = (torch.randn(image.shape, generator=g) * s).to(image.device)
        dL = (torch.randn(st["L_start"].shape, generator=g) * s).to(image.device)
    else:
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


def average_norms(images: torch.Tensor, cfg: Phase6Config, perturb: bool, batch: int = 8) -> dict:
    acc, n = {}, 0
    for i in range(0, images.shape[0], batch):
        r = term_gradient_norms(images[i:i + batch], cfg, perturb, seed=i)
        for k, v in r.items():
            acc[k] = acc.get(k, 0.0) + v
        n += 1
    return {k: v / n for k, v in acc.items()}


def set_w4(images: torch.Tensor, cfg: Phase6Config, verbose: bool = True) -> float:
    """Calculate w4 from the exact start state of `images` (N,3,H,W), store it in cfg.w4 and return it."""
    g = average_norms(images, cfg, perturb=False)
    if not (g["L3"] > 0 and g["L4"] > 0):
        raise RuntimeError(f"cannot balance: gradient norms L3={g['L3']:.3e}, L4={g['L4']:.3e}")
    cfg.w4 = float(cfg.balance_ratio * cfg.w3 * g["L3"] / g["L4"])
    if verbose:
        report(images, cfg)
    return cfg.w4


def report(images: torch.Tensor, cfg: Phase6Config):
    w = W_OF(cfg)
    for name, pert in (("exact start state", False), ("start state + noise of the estimated level", True)):
        g = average_norms(images, cfg, perturb=pert)
        wg = {k: w[k] * g[k] for k in g}
        pos = [v for v in wg.values() if v > 0]
        ratio = max(pos) / min(pos) if pos else float("nan")
        print(f"[balance] {name}: raw |grad| " + " ".join(f"{k}={g[k]:.3e}" for k in g))
        print(f"[balance] {name}: weighted   " + " ".join(f"{k}={wg[k]:.3e}" for k in wg) + f"   max/min = {ratio:.1f}")
    print(f"[balance] w4 = {cfg.w4:.4f} (fixed from now on)  w1={cfg.w1} w2={cfg.w2} w3={cfg.w3}")


def set_w5(images: torch.Tensor, cfg: Phase6Config, sigma: float = 1.0, batch: int = 8, verbose: bool = True) -> float:
    """Weight of Loss 5 (edge keeping). L5 is exactly 0 at the start state (R = R_start), so the 8b rule cannot be used there.
    Rule fixed in advance: evaluate at a damaged state, R_start blurred with a Gaussian of `sigma` (1.0) pixel per channel, and set
        w5 = w4 * |grad_R L4| / |grad_R L5|      (L2 norm of the gradient w.r.t. R of the batch-mean loss, averaged over batches)
    so that w5 * L5 and w4 * L4 pull with the same gradient norm there. Needs cfg.w4. Stores and returns w5."""
    if cfg.w4 is None:
        raise RuntimeError("set_w4 first: w5 is defined relative to w4")
    n4, n5, k = 0.0, 0.0, 0
    for i in range(0, images.shape[0], batch):
        st = build_start(images[i:i + batch], cfg)
        R = gaussian_blur(st["R_start"], sigma).detach().requires_grad_(True)
        out = {**st}
        g4 = torch.autograd.grad(loss_R_smooth(R, cfg, out), R)[0]
        g5 = torch.autograd.grad(loss_edge_keep(R, cfg, out), R)[0]
        n4 += float(g4.norm())
        n5 += float(g5.norm())
        k += 1
    n4, n5 = n4 / k, n5 / k
    if not (n4 > 0 and n5 > 0):
        raise RuntimeError(f"cannot balance Loss 5: gradient norms L4={n4:.3e}, L5={n5:.3e} at the blurred start")
    cfg.w5 = float(cfg.w4 * n4 / n5)
    if verbose:
        print(f"[balance] Loss 5 at R_start blurred (sigma {sigma}): |grad L4|={n4:.3e} |grad L5|={n5:.3e} -> w5 = {cfg.w5:.4f} (fixed from now on)")
    return cfg.w5


def set_w6(images: torch.Tensor, cfg: Phase6Config, shift: float = 0.05, batch: int = 8, verbose: bool = True) -> float:
    """Weight of Loss 6 (brightness keeping). L6 is exactly 0 at R = R_start, so the 8b rule cannot be used there.
    Rule fixed in advance: evaluate L6 at R_start shifted up by `shift` (0.05 = 5% of full range, all channels), and set
        w6 = w4 * |grad_R L4| / |grad_R L6|      (L4 taken at the exact start state; L2 norm of the batch-mean-loss gradient w.r.t. R, averaged over batches)
    so that w6 * L6 and w4 * L4 pull with the same gradient norm. Needs cfg.w4. Stores and returns w6."""
    if cfg.w4 is None:
        raise RuntimeError("set_w4 first: w6 is defined relative to w4")
    n4, n6, k = 0.0, 0.0, 0
    for i in range(0, images.shape[0], batch):
        st = build_start(images[i:i + batch], cfg)
        out = {**st}
        R4 = st["R_start"].detach().clone().requires_grad_(True)
        g4 = torch.autograd.grad(loss_R_smooth(R4, cfg, out), R4)[0]
        R6 = (st["R_start"].detach() + shift).requires_grad_(True)
        g6 = torch.autograd.grad(loss_bright_keep(R6, cfg, out), R6)[0]
        n4 += float(g4.norm())
        n6 += float(g6.norm())
        k += 1
    n4, n6 = n4 / k, n6 / k
    if not (n4 > 0 and n6 > 0):
        raise RuntimeError(f"cannot balance Loss 6: gradient norms L4={n4:.3e}, L6={n6:.3e}")
    cfg.w6 = float(cfg.w4 * n4 / n6)
    if verbose:
        print(f"[balance] Loss 6 at R_start + {shift}: |grad L4|={n4:.3e} |grad L6|={n6:.3e} -> w6 = {cfg.w6:.4f} (fixed from now on)")
    return cfg.w6


def set_w7(images: torch.Tensor, cfg: Phase6Config, batch: int = 8, seed: int = 0, verbose: bool = True) -> float:
    """Weight of Loss 7 (noise consistency). Rule fixed in advance, same form as w5 / w6: at the start state of the NOISY input
    (R = R_start(I + noise), target R_start(I), noise as in training, fixed seed)
        w7 = w4 * |grad_R L4| / |grad_R L7|      (L4 at the exact start state of the clean input; L2 norm of the batch-mean-loss gradient w.r.t. R, averaged over batches)
    so that w7 * L7 and w4 * L4 pull with the same gradient norm. Needs cfg.w4. Stores and returns w7."""
    if cfg.w4 is None:
        raise RuntimeError("set_w4 first: w7 is defined relative to w4")
    g = torch.Generator().manual_seed(seed)
    n4, n7, k = 0.0, 0.0, 0
    for i in range(0, images.shape[0], batch):
        x = images[i:i + batch]
        st = build_start(x, cfg)
        R4 = st["R_start"].detach().clone().requires_grad_(True)
        g4 = torch.autograd.grad(loss_R_smooth(R4, cfg, {**st}), R4)[0]
        st2 = build_start(add_consist_noise(x, st["sigma"], cfg.consist_noise, g), cfg)
        R7 = st2["R_start"].detach().clone().requires_grad_(True)
        g7 = torch.autograd.grad(loss_consist(R7, st["R_start"]), R7)[0]
        n4 += float(g4.norm())
        n7 += float(g7.norm())
        k += 1
    n4, n7 = n4 / k, n7 / k
    if not (n4 > 0 and n7 > 0):
        raise RuntimeError(f"cannot balance Loss 7: gradient norms L4={n4:.3e}, L7={n7:.3e}")
    cfg.w7 = float(cfg.w4 * n4 / n7)
    if verbose:
        print(f"[balance] Loss 7 at the start state of the noisy input ({cfg.consist_noise} noise at sigma_hat): |grad L4|={n4:.3e} |grad L7|={n7:.3e} -> w7 = {cfg.w7:.4f} (fixed from now on)")
    return cfg.w7
