"""Step 1: wavelet cleaning of the dark input I -> cleaned image J.  No reference, no trainable parameter.

The image is split into luma Y and colour differences (I - Y). Each map goes through a 2-level Haar wavelet transform.
Small values in the DETAIL bands are shrunk (they are mostly noise). The LOW band is never changed, so regional brightness stays.
The transform is repeated at 4 one-pixel shifts and averaged, which removes blocky marks (Coifman and Donoho, cycle spinning).
Threshold = clean_k * noise level; noise level = median(|finest diagonal band|) / 0.6745 (Donoho), one value per map."""
import torch
import torch.nn.functional as Fn

from .config import Config

_SHIFTS = ((0, 0), (1, 1), (0, 1), (1, 0))


def haar_split(x: torch.Tensor):
    """One Haar level: (B,1,H,W) with even H, W -> low band and three detail bands of half size."""
    a, b, c, d = x[..., ::2, ::2], x[..., ::2, 1::2], x[..., 1::2, ::2], x[..., 1::2, 1::2]
    return (a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2


def haar_merge(low, h, v, d):
    """Inverse of haar_split."""
    out = low.new_zeros(*low.shape[:2], low.shape[2] * 2, low.shape[3] * 2)
    out[..., ::2, ::2] = (low + h + v + d) / 2
    out[..., ::2, 1::2] = (low - h + v - d) / 2
    out[..., 1::2, ::2] = (low + h - v - d) / 2
    out[..., 1::2, 1::2] = (low - h - v + d) / 2
    return out


def soft(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Soft threshold: values smaller than t become 0, larger ones move towards 0 by t."""
    return x.sign() * (x.abs() - t).clamp_min(0.0)


def noise_level(x: torch.Tensor, floor: float) -> torch.Tensor:
    """Noise standard deviation of every map of (B,1,H,W), shape (B,1,1,1). If the median is 0 (8-bit flat image) `floor` is used."""
    s = haar_split(x)[3].abs().flatten(1).median(dim=1).values / 0.6745
    return torch.where(s < 1e-6, torch.full_like(s, floor), s).view(-1, 1, 1, 1)


def shrink_map(x: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Wavelet shrinkage of one map (B,1,H,W); H and W must be multiples of 2 ** clean_levels."""
    t = cfg.clean_k * noise_level(x, cfg.clean_floor)

    def shrink(y, level):
        low, h, v, d = haar_split(y)
        if level > 1:
            low = shrink(low, level - 1)                       # split the low band again; the last low band is left alone
        return haar_merge(low, soft(h, t), soft(v, t), soft(d, t))

    out = torch.zeros_like(x)
    for dy, dx in _SHIFTS:
        out = out + torch.roll(shrink(torch.roll(x, (-dy, -dx), (2, 3)), cfg.clean_levels), (dy, dx), (2, 3))
    return out / len(_SHIFTS)


@torch.no_grad()
def clean_input(image: torch.Tensor, cfg: Config) -> torch.Tensor:
    """I (B,3,H,W) in [0,1] -> J, same size and range. Use it at NATIVE size: resizing first would mix neighbouring noise."""
    h, w = image.shape[-2:]
    m = 2 ** cfg.clean_levels
    x = Fn.pad(image, (0, (-w) % m, 0, (-h) % m), mode="replicate")          # sizes that are not multiples of 4 are padded, then cropped back
    luma = 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    colour = x - luma
    luma = shrink_map(luma, cfg)
    colour = torch.cat([shrink_map(colour[:, i:i + 1], cfg) for i in range(3)], dim=1)
    return (luma + colour).clamp(0.0, 1.0)[..., :h, :w]
