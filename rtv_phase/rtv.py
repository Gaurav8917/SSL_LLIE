"""Static RTV smoothing (Xu et al. 2012) in PyTorch, and the decomposition I = R x L. No trainable parameter."""
import math                                                    # ceil for the window radius

import torch                                                   # tensors
import torch.nn.functional as Fn                               # padding and convolution

from .config import Config                                     # settings


def blur(x, sigma):   # helper
    """Gaussian blur of every channel of (B,C,H,W), like MATLAB imgaussfilt."""
    r = int(math.ceil(2.0 * sigma))                                            # window radius
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)                # offsets -r..r
    k = torch.exp(-t ** 2 / (2.0 * sigma ** 2))                                # Gaussian shape
    k = k / k.sum()                                                            # weights add to 1
    b, c, h, w = x.shape                                                       # image size
    y = Fn.pad(x.reshape(b * c, 1, h, w), (r, r, r, r), mode="replicate")      # repeat border pixels
    y = Fn.conv2d(Fn.conv2d(y, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))      # across, then down
    return y.reshape(b, c, h, w)                                               # original shape


def diff_x(x):   # helper
    """Right neighbour minus pixel; 0 in the last column."""
    return Fn.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1))   # result


def diff_y(x):   # helper
    """Lower neighbour minus pixel; 0 in the last row."""
    return Fn.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))   # result


def diff_x_t(y):   # helper
    """Transpose of diff_x (last column of y is 0)."""
    return Fn.pad(y[..., :, :-1], (1, 0)) - y   # result


def diff_y_t(y):   # helper
    """Transpose of diff_y (last row of y is 0)."""
    return Fn.pad(y[..., :-1, :], (0, 0, 1, 0)) - y   # result


def weight(g, sigma, cfg):   # helper
    """Smoothing weight from the differences g (B,3,H,W): large on texture, small on real edges."""
    together = blur(g, sigma).abs().mean(dim=1, keepdim=True)          # differences cancel in texture, add up at edges
    u = blur(1.0 / (together + cfg.rtv_eps), sigma)                    # window part of the weight
    v = 1.0 / (g.abs().mean(dim=1, keepdim=True) + cfg.rtv_eps_s)      # pixel part of the weight
    return u * v                                                       # one weight map for all channels


def solve(image, wx, wy, cfg):   # helper
    """Solves (identity + lambda (Dx' wx Dx + Dy' wy Dy)) S = image by preconditioned conjugate gradient."""
    lam = cfg.rtv_lambda                                                               # smoothing strength
    wx = wx * Fn.pad(torch.ones_like(wx[..., :, 1:]), (0, 1))                          # no link past the right border
    wy = wy * Fn.pad(torch.ones_like(wy[..., 1:, :]), (0, 0, 0, 1))                    # no link past the bottom border

    def A(s):                                                                          # left side of the equation
        return s + lam * (diff_x_t(wx * diff_x(s)) + diff_y_t(wy * diff_y(s)))         # stay close + smooth

    diag = 1.0 + lam * (wx + Fn.pad(wx[..., :, :-1], (1, 0)) + wy + Fn.pad(wy[..., :-1, :], (0, 0, 1, 0)))  # diagonal of A
    dot = lambda a, b: (a * b).sum(dim=(2, 3), keepdim=True)                           # inner product per channel
    s = image.clone()                                                                  # start from the input
    r = image - A(s)                                                                   # what is still unsolved
    z = r / diag                                                                       # preconditioned error
    p = z.clone()                                                                      # first search direction
    rz = dot(r, z)                                                                     # error measure
    limit = (cfg.cg_tol ** 2) * dot(image, image)                                      # target squared error
    for i in range(cfg.cg_max):                                                        # solver steps
        if i % 10 == 0 and bool((dot(r, r) <= limit).all()):                           # checked every 10 steps
            break                                                                      # accurate enough
        ap = A(p)                                                                      # A times direction
        alpha = rz / dot(p, ap).clamp_min(1e-30)                                       # step length
        s = s + alpha * p                                                              # move the solution
        r = r - alpha * ap                                                             # update the error
        z = r / diag                                                                   # precondition again
        rz_new = dot(r, z)                                                             # new error measure
        p = z + (rz_new / rz.clamp_min(1e-30)) * p                                     # next direction
        rz = rz_new                                                                    # keep for next step
    return s                                                                           # smoothed image


@torch.no_grad()
def rtv_smooth(image, cfg: Config):   # helper
    """RTV smoothing of an image (B,3,H,W) whose values are about 0..1."""
    s, sigma = image, cfg.rtv_sigma                                    # first estimate and window
    for _ in range(cfg.rtv_iters):                                     # reweighting rounds
        wx = weight(diff_x(s), sigma, cfg)                             # left-right weights
        wy = weight(diff_y(s), sigma, cfg)                             # up-down weights
        s = solve(image, wx, wy, cfg)                                  # smooth with these weights
        sigma = max(sigma / 2.0, 0.5)                                  # smaller window next round
    return s                                                           # structure image


@torch.no_grad()
def illumination(image, cfg: Config):   # helper
    """Dark image I (B,3,H,W) -> illumination L (B,1,H,W) = max over RGB of the RTV-smoothed image."""
    peak = image.amax(dim=1).flatten(1)                                                  # brightest channel of each pixel
    scale = torch.quantile(peak, cfg.norm_quantile, dim=1).clamp_min(cfg.l_floor)        # near-maximum brightness per image
    scale = scale.view(-1, 1, 1, 1)                                                      # shape for division
    smooth = rtv_smooth(image / scale, cfg) * scale                                      # scale up, smooth, scale back
    return smooth.amax(dim=1, keepdim=True).clamp_min(cfg.l_floor)                       # one illumination map


def reflectance(image, L, cfg: Config):   # helper
    """R = I / L, limited to 0..r_max (values above 1 are kept)."""
    return (image / L.clamp_min(cfg.l_floor)).clamp(0.0, cfg.r_max)   # result
