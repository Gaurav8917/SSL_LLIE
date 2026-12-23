"""The two altered copies of a training image that the consistency rules use. Both are built from the image alone (no reference).

  noisy_copy(I)   I + Gaussian noise, std = s * sigma_c per image, s ~ U(noise_s_min, noise_s_max), clamped to [0,1]
  bright_copy(I)  g * I,  g ~ U(bright_g_min, bright_g_max) per image
sigma_c is the Immerkaer noise estimate of the image channels (prep.channel_noise_sigma)."""
import torch

from .config import Config
from .prep import channel_noise_sigma


def _uniform(lo: float, hi: float, n: int, like: torch.Tensor, generator=None) -> torch.Tensor:
    """n random numbers in [lo, hi], shaped (n,1,1,1) for broadcasting over (n,3,H,W)."""
    u = torch.rand(n, generator=generator, device=like.device, dtype=like.dtype)
    return (lo + (hi - lo) * u).view(n, 1, 1, 1)


@torch.no_grad()
def noisy_copy(image: torch.Tensor, cfg: Config, generator=None) -> torch.Tensor:
    """image (B,3,H,W) in [0,1] -> the same image with extra Gaussian noise, clamped to [0,1]."""
    s = _uniform(cfg.noise_s_min, cfg.noise_s_max, image.shape[0], image, generator)
    sigma = channel_noise_sigma(image).view(-1, 1, 1, 1)
    noise = torch.randn(image.shape, generator=generator, device=image.device, dtype=image.dtype)
    return (image + s * sigma * noise).clamp(0.0, 1.0)


@torch.no_grad()
def bright_copy(image: torch.Tensor, cfg: Config, generator=None) -> torch.Tensor:
    """image (B,3,H,W) in [0,1] -> image times a random gain g in [bright_g_min, bright_g_max] (darker or equal)."""
    g = _uniform(cfg.bright_g_min, cfg.bright_g_max, image.shape[0], image, generator)
    return image * g
