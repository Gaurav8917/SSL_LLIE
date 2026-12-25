"""Reflectance denoising module (RDM) of NSR-NET (Gao et al. 2026), with the pair losses of ZS-N2N (Mansour and Heckel 2023).
Our own code, written from the paper. Trained on low-light images only (no reference).

ADAPTATION: NSR-NET applies RDM to its brightened Retinex start image. Here it is applied to the DARK INPUT I,
in the place where run1_phase used wavelet cleaning. NSR-NET also smooths its final enhanced image in the loss;
here the denoiser is trained alone, so only the smoothness of the denoised image is used."""
import torch
import torch.nn as nn
import torch.nn.functional as Fn


class RDM(nn.Module):
    """Predicts the noise f(x); denoised = clamp(x - f(x), delta, 1). Three 3x3 convs (64, 64, 32) + one 1x1 conv."""
    def __init__(self, delta: float = 1e-6):
        super().__init__()
        self.delta = delta
        act = nn.LeakyReLU(0.2)
        self.f = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), act, nn.Conv2d(64, 64, 3, padding=1), act,
                               nn.Conv2d(64, 32, 3, padding=1), act, nn.Conv2d(32, 3, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.f(x)).clamp(self.delta, 1.0)


def diagonal_pair(x: torch.Tensor):
    """(B,C,H,W) -> two half-size images. Every 2x2 block gives the mean of one diagonal and the mean of the other.
    An odd last row or column is left out."""
    h, w = x.shape[-2] // 2 * 2, x.shape[-1] // 2 * 2
    a, b = x[..., 0:h:2, 0:w:2], x[..., 0:h:2, 1:w:2]
    c, d = x[..., 1:h:2, 0:w:2], x[..., 1:h:2, 1:w:2]
    return (b + c) / 2, (a + d) / 2


def smoothness(x: torch.Tensor) -> torch.Tensor:
    """Mean squared difference of neighbouring pixels, both directions."""
    return (x[..., :, 1:] - x[..., :, :-1]).pow(2).mean() + (x[..., 1:, :] - x[..., :-1, :]).pow(2).mean()


def noise_loss(model: RDM, image: torch.Tensor, w_pair: float = 400.0, w_smooth: float = 10.0):
    """NSR-NET eq. 22-23. Returns (total, residual term, consistency term, smoothness term)."""
    i1, i2 = diagonal_pair(image)
    p1, p2 = i1 - model.f(i1), i2 - model.f(i2)                      # half-size estimates, not clamped
    res = Fn.mse_loss(p1, i2) + Fn.mse_loss(p2, i1)                  # each half is the noisy target of the other
    clean = model(image)                                             # full-size denoised image
    c1, c2 = diagonal_pair(clean)
    cons = Fn.mse_loss(p1, c1) + Fn.mse_loss(p2, c2)                 # half-size and full-size answers agree
    sm = smoothness(clean)
    return w_pair * (res + cons) + w_smooth * sm, res, cons, sm
