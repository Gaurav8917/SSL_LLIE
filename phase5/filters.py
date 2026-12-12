"""The three smoothing filters of the three-filter start (user's step 3): WLS, bilateral, multiscale Gaussian.

All work on a batch of 1-channel maps (B, 1, H, W) in [0, 1] and need no gradient.
The formulas follow the saliency plan (Eqs. 4-6, 9-11) where it gives them. It gives NO numeric settings, so every
setting is a config entry marked [interim] in config.py. Where the plan gives no formula (WLS weights) the Farbman
form is used. Nothing here is tuned.
"""
import math

import torch
import torch.nn.functional as F


def _shift_pad(x, r):
    return F.pad(x, (r, r, r, r), mode="replicate")


def gaussian_smooth(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian, kernel radius ceil(3 sigma), replicate padding (works for any image size)."""
    r = max(1, int(math.ceil(3.0 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t ** 2) / (2.0 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    x = _shift_pad(x, r)
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def multiscale_gaussian(x: torch.Tensor, sigmas) -> torch.Tensor:
    """Equal-weight (1/3 each) average of Gaussian smoothings at the given scales (plan Eqs. 9-11)."""
    return sum(gaussian_smooth(x, s) for s in sigmas) / len(sigmas)


def bilateral(x: torch.Tensor, radius: int, sigma_s: float, sigma_r: float) -> torch.Tensor:
    """Bilateral filter on a 1-channel map: weight = exp(-d^2 / 2 sigma_s^2) * exp(-(difference)^2 / 2 sigma_r^2)."""
    xp = _shift_pad(x, radius)
    h, w = x.shape[-2:]
    num = torch.zeros_like(x)
    den = torch.zeros_like(x)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nb = xp[..., radius + dy: radius + dy + h, radius + dx: radius + dx + w]
            wgt = math.exp(-(dx * dx + dy * dy) / (2.0 * sigma_s ** 2)) * torch.exp(-((nb - x) ** 2) / (2.0 * sigma_r ** 2))
            num = num + wgt * nb
            den = den + wgt
    return num / den


def wls(x: torch.Tensor, lam: float, alpha: float, eps: float, guide_offset: float, iters: int) -> torch.Tensor:
    """Weighted least squares smoothing (Farbman et al. 2008), solved by Jacobi-preconditioned conjugate gradient.

    minimise  sum (u - g)^2 + lam (ax (du/dx)^2 + ay (du/dy)^2),  ax = (|d l/dx|^alpha + eps)^-1,  l = log(g + guide_offset).
    The system (I + lam * L_w) u = g is symmetric positive definite; `iters` fixed CG steps (not run to convergence
    on large images; the residual is printed by `wls_residual` in tests)."""
    g = x
    ell = torch.log(g + guide_offset)
    dxl = ell[..., :, 1:] - ell[..., :, :-1]
    dyl = ell[..., 1:, :] - ell[..., :-1, :]
    ax = 1.0 / (dxl.abs() ** alpha + eps)          # weight of the horizontal link between (i, j) and (i, j+1)
    ay = 1.0 / (dyl.abs() ** alpha + eps)

    def apply(u):
        out = u.clone()
        fx = lam * ax * (u[..., :, 1:] - u[..., :, :-1])
        fy = lam * ay * (u[..., 1:, :] - u[..., :-1, :])
        out[..., :, :-1] = out[..., :, :-1] - fx
        out[..., :, 1:] = out[..., :, 1:] + fx
        out[..., :-1, :] = out[..., :-1, :] - fy
        out[..., 1:, :] = out[..., 1:, :] + fy
        return out

    diag = torch.ones_like(g)
    diag[..., :, :-1] += lam * ax
    diag[..., :, 1:] += lam * ax
    diag[..., :-1, :] += lam * ay
    diag[..., 1:, :] += lam * ay

    u = g.clone()
    r = g - apply(u)
    z = r / diag
    p = z.clone()
    rz = (r * z).sum(dim=(1, 2, 3), keepdim=True)
    for _ in range(iters):
        Ap = apply(p)
        a = rz / ((p * Ap).sum(dim=(1, 2, 3), keepdim=True) + 1e-20)
        u = u + a * p
        r = r - a * Ap
        z = r / diag
        rz_new = (r * z).sum(dim=(1, 2, 3), keepdim=True)
        p = z + (rz_new / (rz + 1e-20)) * p
        rz = rz_new
    wls.last_apply = apply     # kept so a test can measure the residual
    return u


def wls_residual(u, g, apply):
    """Relative residual |(I + lam L) u - g| / |g| per image (for tests)."""
    r = apply(u) - g
    return (r.flatten(1).norm(dim=1) / g.flatten(1).norm(dim=1))
