"""Start state (Route A): everything that is built from the input image alone (no gradient, no noise added, no reference).
The reflectance is the input divided by the SMOOTH illumination L_s, so texture and fine edges stay in R and L_start is smooth."""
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


def _gauss_blur(t: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (N,C,H,W): radius ceil(2 sigma) (like MATLAB imgaussfilt), replicate padding."""
    r = int(math.ceil(2.0 * sigma))
    x = torch.arange(-r, r + 1, device=t.device, dtype=t.dtype)
    k = torch.exp(-x ** 2 / (2.0 * sigma ** 2))
    k = k / k.sum()
    n, c, h, w = t.shape
    t = Fn.pad(t.reshape(n * c, 1, h, w), (r, r, r, r), mode="replicate")
    t = Fn.conv2d(Fn.conv2d(t, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))
    return t.reshape(n, c, h, w)


def fill_black(R: torch.Tensor, valid: torch.Tensor, sigma: float) -> torch.Tensor:
    """Pure black pixels have no colour (R = 0 there and would stay black specks): give them the average of the nearby known values."""
    fill = _gauss_blur(R * valid, sigma) / _gauss_blur(valid, sigma).clamp_min(1e-3)
    return torch.where(valid > 0, R, fill)


@torch.no_grad()
def build_start(image: torch.Tensor, cfg: Config) -> dict:
    """image (B,3,H,W) in [0,1] -> dict:
       L0       max-RGB map
       sigma    Immerkaer noise estimate of L0, (B,)
       L_s      bilateral(L0), range width sigma_r = max(sigma_k * sigma, sigma_r_min): the smooth illumination, only the major structure
       F        brightness target (2/pi) * atan(psi * L_s)
       R_div    I / L_s   (reflectance: colour, texture, fine edges and noise), black pixels filled from their neighbours
       R_start  clamp(R * F)    (the brightened image; the network starts exactly here)
       L_start  clamp(L_s / F)  (smooth; R_start * L_start = I wherever nothing is clipped)"""
    L0 = max_rgb(image)
    sigma = immerkaer_sigma(L0)
    sigma_r = (cfg.sigma_k * sigma).clamp_min(cfg.sigma_r_min)
    L_s = bilateral_map(L0, cfg.bil_radius, cfg.bil_sigma_s, sigma_r)
    m = L0.mean(dim=(1, 2, 3), keepdim=True).clamp_min(cfg.eps_div)      # mean of the max-RGB map, per image
    psi = cfg.psi_base + (1.0 - m) / m                                    # darker image -> larger psi -> stronger brightening
    F = (2.0 / math.pi) * torch.atan(psi * L_s)
    R_div = fill_black(image / L_s.clamp_min(cfg.eps_div), (L0 >= cfg.eps_div).to(image.dtype), cfg.fill_sigma)
    R_start = (R_div * F).clamp(0.0, 1.0)
    L_start = (L_s / F.clamp_min(cfg.eps_div)).clamp(0.0, 1.0)
    return {"L0": L0, "sigma": sigma, "L_s": L_s, "F": F, "R_div": R_div, "R_start": R_start, "L_start": L_start}
