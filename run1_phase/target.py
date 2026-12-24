"""Sets the constant c of the brightness target ONCE before training, from the low-light training images only (no reference).
Rule: the mean of the new target F over the training images equals the mean of the target of fixing_model_phase,
      F_old = (2/pi) * atan((10 + (1 - m) / m) * L_s),  m = mean of L0.
So the new formula keeps the same average brightness; only its reaction to a darker or brighter photo changes."""
import math

import torch

from .config import Config
from .prep import bilateral_map, immerkaer_sigma, max_rgb, relative_brightness


@torch.no_grad()
def target_samples(cleaned: torch.Tensor, cfg: Config, step: int = 4):
    """One cleaned image J (1,3,H,W) -> (every step-th pixel of L_s / typical brightness, mean of F_old)."""
    L0 = max_rgb(cleaned)
    L_s = bilateral_map(L0, cfg.bil_radius, cfg.bil_sigma_s, (cfg.sigma_k * immerkaer_sigma(L0)).clamp_min(cfg.sigma_r_min))
    m = L0.mean().clamp_min(cfg.eps_div)
    F_old = (2.0 / math.pi) * torch.atan((cfg.psi_base + (1.0 - m) / m) * L_s)
    return relative_brightness(L_s, cfg)[..., ::step, ::step].flatten(), F_old.mean().item()


def set_c(samples, cfg: Config) -> float:
    """samples = list of target_samples(...) of the training images. Finds c by bisection, stores it in cfg.c_target and returns it."""
    goal = sum(s[1] for s in samples) / len(samples)
    lo, hi = 0.01, 100.0
    for _ in range(50):                                        # the mean of F grows with c, so bisection finds the only solution
        c = math.sqrt(lo * hi)
        mean_F = sum(((2.0 / math.pi) * torch.atan(c * r)).mean().item() for r, _ in samples) / len(samples)
        lo, hi = (c, hi) if mean_F < goal else (lo, c)
    cfg.c_target = float(c)
    print(f"[target] c = {c:.4f} from {len(samples)} low-light training images (mean F = {mean_F:.4f}, old formula {goal:.4f}); fixed from now on")
    return cfg.c_target
