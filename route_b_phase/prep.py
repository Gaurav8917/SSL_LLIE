"""Start state: everything that is built from the input image alone (no gradient, no noise added, no reference)."""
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


def channel_noise_sigma(image: torch.Tensor) -> torch.Tensor:
    """Noise standard deviation of the RGB image, ONE number per image (B,): the Immerkaer estimate of each channel, averaged over the 3 channels."""
    if image.dim() != 4 or image.shape[1] != 3:
        raise ValueError(f"channel_noise_sigma needs an RGB batch (B,3,H,W), got {tuple(image.shape)}")
    return torch.stack([immerkaer_sigma(image[:, c:c + 1]) for c in range(3)], dim=0).mean(dim=0)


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


@torch.no_grad()
def build_start(image: torch.Tensor, cfg: Config) -> dict:
    """image (B,3,H,W) in [0,1] -> dict:
       L0       max-RGB map
       sigma    Immerkaer noise estimate of L0, (B,)
       L_s      bilateral(L0), range width sigma_r = max(sigma_k * sigma, sigma_r_min)
       F        brightness target (2/pi) * atan(psi * L_s)
       R0       I / L0           (colour only: its largest channel is 1)
       R_start  clamp(R0 * F)    (the brightened image; the network starts exactly here)
       L_start  clamp(L0 / F)    (R_start * L_start = I wherever L0 <= F)"""
    L0 = max_rgb(image)
    sigma = immerkaer_sigma(L0)
    sigma_r = (cfg.sigma_k * sigma).clamp_min(cfg.sigma_r_min)
    L_s = bilateral_map(L0, cfg.bil_radius, cfg.bil_sigma_s, sigma_r)
    m = L0.mean(dim=(1, 2, 3), keepdim=True).clamp_min(cfg.eps_div)      # mean of the max-RGB map, per image
    psi = cfg.psi_base + (1.0 - m) / m                                    # darker image -> larger psi -> stronger brightening
    F = (2.0 / math.pi) * torch.atan(psi * L_s)
    R0 = image / L0.clamp_min(cfg.eps_div)
    R_start = (R0 * F).clamp(0.0, 1.0)
    L_start = (L0 / F.clamp_min(cfg.eps_div)).clamp(0.0, 1.0)
    return {"L0": L0, "sigma": sigma, "L_s": L_s, "F": F, "R0": R0, "R_start": R_start, "L_start": L_start}
