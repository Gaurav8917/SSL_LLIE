"""Start state: everything that is built from the cleaned image J alone (no gradient, no noise added, no reference)."""
import math

import torch
import torch.nn.functional as Fn

from .config import Config

# Immerkaer (1996) 3x3 mask: its response ignores smooth image content and keeps the noise
_IMMERKAER = (1.0, -2.0, 1.0, -2.0, 4.0, -2.0, 1.0, -2.0, 1.0)


def max_rgb(image: torch.Tensor) -> torch.Tensor:
    """L0: per-pixel maximum over R, G, B.  (B,3,H,W) -> (B,1,H,W)."""
    return image.max(dim=1, keepdim=True)[0]


def immerkaer_sigma(v: torch.Tensor) -> torch.Tensor:
    """Noise standard deviation of a 1-channel map, ONE number per image (B,), in the intensity units of v."""
    if v.dim() != 4 or v.shape[1] != 1:
        raise ValueError(f"immerkaer_sigma needs the 1-channel max-RGB map (B,1,H,W), got {tuple(v.shape)}")
    k = torch.tensor(_IMMERKAER, device=v.device, dtype=v.dtype).view(1, 1, 3, 3)
    r = Fn.conv2d(v, k)
    return r.abs().mean(dim=(1, 2, 3)) * math.sqrt(math.pi / 2.0) / 6.0


def bilateral_map(x: torch.Tensor, radius: int, sigma_s: float, sigma_r: torch.Tensor) -> torch.Tensor:
    """Bilateral filter of a 1-channel map. sigma_r (B,) is a separate range width for every image."""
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


def relative_brightness(L_s: torch.Tensor, cfg: Config) -> torch.Tensor:
    """(L_s + eps) / G, where G is the image's typical brightness = geometric mean of (L_s + eps).
    If a photo gets darker by a common factor, L_s and G shrink together, so this map (and F) stays almost the same."""
    a = L_s + cfg.target_eps
    return a / a.log().mean(dim=(1, 2, 3), keepdim=True).exp()


@torch.no_grad()
def build_start(image: torch.Tensor, cfg: Config) -> dict:
    """image = cleaned image J (B,3,H,W) in [0,1] -> dict:
       L0       max-RGB map
       sigma    Immerkaer noise estimate of L0, (B,)
       L_s      bilateral(L0), range width sigma_r = max(sigma_k * sigma, sigma_r_min)
       F        brightness target (2/pi) * atan(c * (L_s + eps) / G), see relative_brightness
       R0       J / L0           (colour only: its largest channel is 1)
       R_start  clamp(R0 * F)    (the brightened image; the network starts exactly here)
       L_start  clamp(L0 / F)    (R_start * L_start = J wherever L0 <= F)"""
    if cfg.c_target is None:
        raise ValueError("c_target is not set: run target.set_c first")
    L0 = max_rgb(image)
    sigma = immerkaer_sigma(L0)
    sigma_r = (cfg.sigma_k * sigma).clamp_min(cfg.sigma_r_min)
    L_s = bilateral_map(L0, cfg.bil_radius, cfg.bil_sigma_s, sigma_r)
    F = (2.0 / math.pi) * torch.atan(cfg.c_target * relative_brightness(L_s, cfg))
    R0 = image / L0.clamp_min(cfg.eps_div)
    R_start = (R0 * F).clamp(0.0, 1.0)
    L_start = (L0 / F.clamp_min(cfg.eps_div)).clamp(0.0, 1.0)
    return {"L0": L0, "sigma": sigma, "L_s": L_s, "F": F, "R0": R0, "R_start": R_start, "L_start": L_start}
