"""Decision 8b: set the weight w4 of Loss 4 once, from gradients at the start state, and check that no term dominates.

Gradients are taken with respect to the two corrections (dR, dL) of the network output, at dR = dL = 0 (the start state).
  w4 = balance_ratio * w3 * |grad L3| / |grad L4|     (|.| = L2 norm of the gradient of the batch-mean loss, averaged over batches)
w1, w2, w3 stay at the base values (8a). After this w4 is a fixed number (saved in config.json); nothing is changed during training.
A second report uses a start state perturbed by noise of the estimated level (dR, dL ~ N(0, sigma_hat^2)): the L1 terms have a
gradient of constant size, so this shows how strong each term pulls on a state that is not exact.
"""
import torch

from .config import Phase6Config
from .losses import raw_terms
from .model import project_st
from .prep import build_start

W_OF = lambda cfg: {"L1": cfg.w1, "L2": cfg.w2, "L3": cfg.w3, "L4": cfg.w4 if cfg.w4 is not None else 1.0}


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
