"""
Utilities: reproducibility, checkpoints, image I/O and the two full-reference
metrics used in the paper (Sec. IV-A3: PSNR and SSIM).
"""

import os
import random
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(path: str, model, optimizer=None, epoch: int = 0,
                    extra: Optional[Dict] = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {"model": model.state_dict(), "epoch": epoch}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str, model, optimizer=None, map_location="cpu") -> Dict:
    payload = torch.load(path, map_location=map_location)
    state = payload.get("model", payload)
    # The GAP-A2 noise estimator is a training-only helper; checkpoints that
    # contain it must load into a model built without it (evaluate/inference).
    if not hasattr(model, "noise_est"):
        state = {k: v for k, v in state.items() if not k.startswith("noise_est.")}
    model.load_state_dict(state)
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload


# --------------------------------------------------------------------------- #
# Image I/O
# --------------------------------------------------------------------------- #
def save_image(tensor: torch.Tensor, path: str) -> None:
    """Write a (3, H, W) or (1, 3, H, W) tensor in [0, 1] as an 8-bit PNG."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    array = torch.clamp(tensor.detach().cpu(), 0.0, 1.0)
    array = (array.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(array).save(path)


def pad_to_multiple(x: torch.Tensor, multiple: int = 1):
    """Reflect-pad so H and W are multiples of `multiple`.

    S2UNet is fully convolutional with no downsampling, so no padding is
    required; this helper exists only for convenience if the network is ever
    extended.  Returns the padded tensor and the original (H, W).
    """
    if multiple <= 1:
        return x, (x.shape[-2], x.shape[-1])
    h, w = x.shape[-2], x.shape[-1]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, (h, w)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _to_numpy(x: torch.Tensor) -> np.ndarray:
    if x.dim() == 4:
        x = x[0]
    return torch.clamp(x.detach().cpu(), 0.0, 1.0).permute(1, 2, 0).numpy()


def rgb_to_y(image: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma, the 'Y channel' convention used by many LLIE papers.

    image: (H, W, 3) in [0, 1].  Returns (H, W) in [0, 1].
    """
    return (16.0 + 65.481 * image[..., 0]
            + 128.553 * image[..., 1]
            + 24.966 * image[..., 2]) / 255.0


def psnr(pred: torch.Tensor, target: torch.Tensor,
         channel: str = "rgb") -> float:
    """Peak signal-to-noise ratio in dB.

    channel = "rgb" computes it over the three colour channels; channel = "y"
    computes it on the luma channel.  The paper does not state which
    convention it used, so evaluate.py reports both (EXPLANATION.txt 6.6).
    """
    p, t = _to_numpy(pred), _to_numpy(target)
    if channel == "y":
        p, t = rgb_to_y(p), rgb_to_y(t)
    mse = float(np.mean((p - t) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def _gaussian_window(size: int, sigma: float) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)


def _filter2(image: np.ndarray, window: np.ndarray) -> np.ndarray:
    """'valid' 2-D correlation of a single-channel image with a small window."""
    kh, kw = window.shape
    h, w = image.shape
    out_h, out_w = h - kh + 1, w - kw + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError("Image smaller than the SSIM window (11x11).")
    strided = np.lib.stride_tricks.as_strided(
        image,
        shape=(out_h, out_w, kh, kw),
        strides=image.strides + image.strides,
    )
    return np.einsum("ijkl,kl->ij", strided, window)


def _ssim_single(p: np.ndarray, t: np.ndarray,
                 win_size: int = 11, sigma: float = 1.5) -> float:
    """SSIM of one single-channel image pair, Wang et al. 2004 (ref. [59]).

    Gaussian window 11x11 with sigma = 1.5, C1 = (0.01)^2, C2 = (0.03)^2,
    data range 1.0 - the definition given in the original SSIM paper.
    """
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    window = _gaussian_window(win_size, sigma)
    p = np.ascontiguousarray(p, dtype=np.float64)
    t = np.ascontiguousarray(t, dtype=np.float64)

    mu_p = _filter2(p, window)
    mu_t = _filter2(t, window)
    mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t

    sigma_p2 = _filter2(p * p, window) - mu_p2
    sigma_t2 = _filter2(t * t, window) - mu_t2
    sigma_pt = _filter2(p * t, window) - mu_pt

    numerator = (2 * mu_pt + c1) * (2 * sigma_pt + c2)
    denominator = (mu_p2 + mu_t2 + c1) * (sigma_p2 + sigma_t2 + c2)
    return float(np.mean(numerator / denominator))


def ssim(pred: torch.Tensor, target: torch.Tensor,
         channel: str = "rgb") -> float:
    """Structural similarity.  'rgb' averages the three channels."""
    p, t = _to_numpy(pred).astype(np.float64), _to_numpy(target).astype(np.float64)
    if channel == "y":
        return _ssim_single(rgb_to_y(p), rgb_to_y(t))
    return float(np.mean([_ssim_single(p[..., c], t[..., c]) for c in range(3)]))


class AverageMeter:
    """Running mean."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0
