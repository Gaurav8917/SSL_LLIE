"""Steps 2-7 of the Phase 6 pipeline: everything that builds the start state from the input image. No gradient, no
synthetic noise: the only input is the image itself."""
import math

import torch
import torch.nn.functional as Fn

from . import _BASE  # noqa: F401
from s2unet.losses import histogram_equalize  # noqa: E402

from .config import Phase6Config

_IMMERKAER = (1.0, -2.0, 1.0, -2.0, 4.0, -2.0, 1.0, -2.0, 1.0)


def max_rgb(image: torch.Tensor) -> torch.Tensor:
    return image.max(dim=1, keepdim=True)[0]


def immerkaer_sigma(v: torch.Tensor) -> torch.Tensor:
    """Immerkaer (1996) noise std, one number per image. v MUST be a 1-channel map (B, 1, H, W): the max-RGB map,
    never the three RGB channels separately. Returns (B,) in the same intensity units as v."""
    if v.dim() != 4 or v.shape[1] != 1:
        raise ValueError(f"immerkaer_sigma needs the 1-channel max-RGB map (B,1,H,W), got {tuple(v.shape)}")
    k = torch.tensor(_IMMERKAER, device=v.device, dtype=v.dtype).view(1, 1, 3, 3)
    r = Fn.conv2d(v, k)
    return r.abs().mean(dim=(1, 2, 3)) * math.sqrt(math.pi / 2.0) / 6.0


def bilateral_map(x: torch.Tensor, radius: int, sigma_s: float, sigma_r: torch.Tensor) -> torch.Tensor:
    """Bilateral filter of a 1-channel map with a PER-IMAGE range width sigma_r (B,). Same weights as phase5.filters.bilateral
    (exp(-d^2/2 sigma_s^2) * exp(-(difference)^2/2 sigma_r^2), replicate padding); x and sigma_r share one intensity scale."""
    sr = sigma_r.to(x.dtype).view(-1, 1, 1, 1)
    xp = Fn.pad(x, (radius, radius, radius, radius), mode="replicate")
    h, w = x.shape[-2:]
    num, den = torch.zeros_like(x), torch.zeros_like(x)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nb = xp[..., radius + dy: radius + dy + h, radius + dx: radius + dx + w]
            wgt = math.exp(-(dx * dx + dy * dy) / (2.0 * sigma_s ** 2)) * torch.exp(-((nb - x) ** 2) / (2.0 * sr ** 2))
            num = num + wgt * nb
            den = den + wgt
    return num / den


@torch.no_grad()
def build_start(image: torch.Tensor, cfg: Phase6Config) -> dict:
    """image (B,3,H,W) in [0,1]  ->  dict with
       L0      max-RGB map                                   (step 2)
       sigma   Immerkaer noise estimate of L0, (B,)          (step 3)
       sigma_r = max(sigma_k * sigma, sigma_r_min), (B,)     (step 3)  same intensity scale as L0
       L_s     bilateral(L0; sigma_r)                         (step 4)
       F       target of the anchor, also used in the start (step 5): HE of L_s, or the arctan curve of L_s (cfg.target)
       R0      I / max(L0, eps)                               (step 6)
       R_start R0 * F, in [0,1]                               (step 7)
       L_start clamp(L0 / max(F, eps), 0, 1)                  (step 7)
    The start reproduces the input exactly (R_start * L_start == I) wherever L0 / F <= 1 and F > eps. It is not exact where
    L0 / F > 1 (the HE target is darker than the input) because L is limited to [0, 1]; `start_exact_fraction` reports that."""
    L0 = max_rgb(image)
    sigma = immerkaer_sigma(L0)
    sigma_r = (cfg.sigma_k * sigma).clamp_min(cfg.sigma_r_min)
    L_s = bilateral_map(L0, cfg.bil_radius, cfg.bil_sigma_s, sigma_r)
    extra = {}
    if cfg.target == "he":
        F = histogram_equalize(L_s, cfg.he_bins)
    elif cfg.target == "arctan":
        m = L0.mean(dim=(1, 2, 3), keepdim=True).clamp_min(cfg.eps_div)      # Imean = mean of the max-RGB map, per image
        psi = cfg.psi_base + (1.0 - m) / m                                    # Eq.(8) of the saliency paper
        F = (2.0 / math.pi) * torch.atan(psi * L_s)                           # Eq.(7)
        extra["psi"] = psi.view(-1)
    else:
        raise ValueError(f"unknown target '{cfg.target}' (use 'he' or 'arctan')")
    R0 = image / L0.clamp_min(cfg.eps_div)
    R_start = (R0 * F).clamp(0.0, 1.0)
    L_start = (L0 / F.clamp_min(cfg.eps_div)).clamp(0.0, 1.0)
    err = (R_start * L_start - image).abs().amax(dim=1, keepdim=True)
    return {"L0": L0, "sigma": sigma, "sigma_r": sigma_r, "L_s": L_s, "F": F, "R0": R0,
            "R_start": R_start, "L_start": L_start, "start_exact_fraction": (err < 1e-5).float().mean(), **extra}


def add_consist_noise(image: torch.Tensor, sigma: torch.Tensor, mode: str = "signal", generator=None) -> torch.Tensor:
    """Synthetic noise for Loss 7, at the level of the image's own estimate sigma_hat (B,), in image units. Reference-free.
    "signal": variance sigma^2 * I_c / mean(I)  (per image mean over all channels / pixels; Poisson-like: brighter pixels get more noise, mean variance ~ sigma^2)
    "gauss" : variance sigma^2.
    The result is clamped to [0, 1]. `generator` (CPU torch.Generator) makes it repeatable; the noise is made on the CPU and moved."""
    if mode not in ("signal", "gauss"):
        raise ValueError(f"unknown consist_noise {mode!r} (use 'signal' or 'gauss')")
    z = torch.randn(image.shape, generator=generator).to(image.device, image.dtype)
    s = sigma.view(-1, 1, 1, 1).to(image.dtype)
    if mode == "signal":
        mean = image.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
        z = z * torch.sqrt((image / mean).clamp_min(0.0))
    return (image + s * z).clamp(0.0, 1.0)
