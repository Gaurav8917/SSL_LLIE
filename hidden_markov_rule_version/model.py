"""Phase 6 network (decision 7b): a small U-Net with residual blocks, trained from scratch.

    input   (R_start, L_start)  4 channels, built by prep.build_start from the image only
    output  corrections (dR, dL)  4 channels; the last convolution is zero-initialised, so training starts exactly at the start state
    R = Pi_[0,1](R_start + dR),  L = Pi_[0,1](L_start + dL)       straight-through projection
The enhanced image is R (not R * L).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .config import Phase6Config
from .prep import add_consist_noise, build_start


def project_st(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Straight-through projection: the forward value is exactly clamp(x, lo, hi); the gradient is the identity everywhere."""
    return x.clamp(lo, hi).detach() + (x - x.detach())


class ResBlock(nn.Module):
    def __init__(self, c: int, slope: float):
        super().__init__()
        self.a, self.b, self.act = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1), nn.LeakyReLU(slope)

    def forward(self, x):
        return x + self.b(self.act(self.a(x)))


class SCAttention(nn.Module):
    """Simplified spatial-channel attention (the form used in the S2UNet initial-decomposition module, Liu et al. 2026):
        out = x * Wc * Ws,   Wc = sigmoid(conv1x1(LReLU(conv1x1(GAP(x)))))  (C -> C/4 -> C),   Ws = sigmoid(conv7x7(x))  (C -> 1).
    Written here from the description, not copied from the base code. Parameters: C*(C/4)*2 + C/4 + C + 49*C + 1."""
    def __init__(self, c: int, slope: float, reduction: int = 4, kernel: int = 7):
        super().__init__()
        hid = max(1, c // reduction)
        self.channel = nn.Sequential(nn.Conv2d(c, hid, 1), nn.LeakyReLU(slope), nn.Conv2d(hid, c, 1), nn.Sigmoid())
        self.spatial = nn.Sequential(nn.Conv2d(c, 1, kernel, padding=kernel // 2), nn.Sigmoid())

    def forward(self, x):
        return x * self.channel(x.mean(dim=(2, 3), keepdim=True)) * self.spatial(x)


class KANLiteBlock(nn.Module):
    """KAN-style residual block: y = x + conv3x3(SiLU(x)) + conv1x1(RBF(tanh(x))).
    RBF: `grid` Gaussian bumps per input channel on a fixed grid over [-1, 1] (width = grid spacing), so the 1x1 layer mixes
    one learnable 1-D function per input channel into every output channel (the spline part of a KAN layer, FastKAN-style).
    It is not a full KAN-conv (that puts a spline on every kernel element and would need ~5x the parameters)."""
    def __init__(self, c: int, grid: int = 5):
        super().__init__()
        if grid < 2:
            raise ValueError("kan_grid must be at least 2")
        self.base = nn.Conv2d(c, c, 3, padding=1)
        self.spline = nn.Conv2d(c * grid, c, 1)
        self.register_buffer("centres", torch.linspace(-1.0, 1.0, grid).view(1, 1, grid, 1, 1))
        self.width = 2.0 / (grid - 1)

    def forward(self, x):
        z = torch.tanh(x).unsqueeze(2)                                           # (B, C, 1, H, W)
        phi = torch.exp(-(((z - self.centres) / self.width) ** 2))               # (B, C, G, H, W)
        return x + self.base(Fn.silu(x)) + self.spline(phi.flatten(1, 2))


class SmallUNet(nn.Module):
    def __init__(self, cfg: Phase6Config, cin: int = 4, cout: int = 4):
        super().__init__()
        ch = [cfg.base_ch * 2 ** i for i in range(cfg.levels)]
        s = cfg.slope
        self.n_down = cfg.levels - 1
        self.inc = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.enc = nn.ModuleList([nn.Sequential(*[ResBlock(c, s) for _ in range(cfg.res_per_level)]) for c in ch])
        self.down = nn.ModuleList([nn.Conv2d(ch[i], ch[i + 1], 3, stride=2, padding=1) for i in range(self.n_down)])
        if cfg.bot_block == "res":
            self.bot = nn.Sequential(*[ResBlock(ch[-1], s) for _ in range(cfg.res_bottleneck)])
        elif cfg.bot_block == "kan":
            self.bot = nn.Sequential(*[KANLiteBlock(ch[-1], cfg.kan_grid) for _ in range(cfg.res_bottleneck)])
        else:
            raise ValueError(f"unknown bot_block {cfg.bot_block!r} (use 'res' or 'kan')")
        if cfg.attention not in ("none", "sc"):
            raise ValueError(f"unknown attention {cfg.attention!r} (use 'none' or 'sc')")
        self.att = (nn.ModuleList([SCAttention(c, s) for c in ch]) if cfg.attention == "sc" else None)      # one per encoder level, after its blocks
        self.att_bot = SCAttention(ch[-1], s) if cfg.attention == "sc" else None                           # after the bottleneck
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(self.n_down)])
        self.fuse = nn.ModuleList([nn.Conv2d(2 * ch[i], ch[i], 3, padding=1) for i in range(self.n_down)])
        self.out = nn.Conv2d(ch[0], cout, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h, w = x.shape[-2:]
        m = 2 ** self.n_down
        ph, pw = (-h) % m, (-w) % m
        if ph or pw:                                          # any image size: pad to a multiple of 2^(levels-1), crop back
            x = Fn.pad(x, (0, pw, 0, ph), mode="replicate")
        x, skips = self.inc(x), []
        for i, e in enumerate(self.enc):
            x = e(x)
            if self.att is not None:
                x = self.att[i](x)
            if i < self.n_down:
                skips.append(x)
                x = self.down[i](x)
        x = self.bot(x)
        if self.att_bot is not None:
            x = self.att_bot(x)
        for i in reversed(range(self.n_down)):
            x = self.fuse[i](torch.cat([self.up[i](x), skips[i]], dim=1))
        return self.out(x)[..., :h, :w]


def luma_bt601(x: torch.Tensor) -> torch.Tensor:
    """Luma 0.299 R + 0.587 G + 0.114 B of an (N, 3, H, W) image (the weights used by the texture diagnostics and by the split Loss 4)."""
    return 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _luma(x: torch.Tensor) -> torch.Tensor:
    """BT.601 luma of an RGB image in [0, 1] (the weights the Y metric uses, without the +16 offset)."""
    w = torch.tensor([65.481, 128.553, 24.966], device=x.device, dtype=x.dtype).view(1, 3, 1, 1) / 255.0
    return (x * w).sum(dim=1, keepdim=True)


def exposure_hold(R: torch.Tensor, R_start: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per image: R * (mean luma of R_start / mean luma of R), clamped to [0, 1]. Uses the start state only (no reference)."""
    ys = luma_bt601(R_start.clamp(0.0, 1.0)).mean(dim=(1, 2, 3), keepdim=True)
    y = luma_bt601(R).mean(dim=(1, 2, 3), keepdim=True).clamp_min(eps)
    return (R * (ys / y)).clamp(0.0, 1.0)


def color_balance(R: torch.Tensor, mode: str = "none", eps: float = 1e-4) -> torch.Tensor:
    """Reference-free colour balance of the OUTPUT image. 'gray_world': channel c is scaled by mean_all / mean_c (per image), then clamped
    to [0, 1]. 'gray_world_luma': the same, then every pixel is rescaled so its luma is what it was before (only the colour changes), clamped.
    The training forward pass does not use it."""
    if mode == "none":
        return R
    if mode not in ("gray_world", "gray_world_luma"):
        raise ValueError(f"unknown out_color_balance {mode!r} (use 'none', 'gray_world' or 'gray_world_luma')")
    m = R.mean(dim=(2, 3), keepdim=True)
    G = (R * (m.mean(dim=1, keepdim=True) / m.clamp_min(eps))).clamp(0.0, 1.0)
    if mode == "gray_world":
        return G
    return (G * (_luma(R) / _luma(G).clamp_min(eps))).clamp(0.0, 1.0)


def gaussian_blur(t: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian (radius ceil(3 sigma), replicate padding) applied to every channel of (N, C, H, W)."""
    r = int(math.ceil(3.0 * sigma))
    x = torch.arange(-r, r + 1, device=t.device, dtype=t.dtype)
    k = torch.exp(-x ** 2 / (2.0 * sigma ** 2))
    k = k / k.sum()
    n, c, h, w = t.shape
    t = Fn.pad(t.reshape(n * c, 1, h, w), (r, r, r, r), mode="replicate")
    t = Fn.conv2d(Fn.conv2d(t, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))
    return t.reshape(n, c, h, w)


def add_cored_detail(R: torch.Tensor, st: dict, cfg: Phase6Config) -> torch.Tensor:
    """Output step (reference-free): R + soft_threshold(R_start - gaussian(R_start), T) clamped to [0, 1], with the per-pixel noise threshold
    T = detail_k * sigma_hat * F / max(L0, eps_div)  (F / L0 = how much the pipeline amplifies the input at that pixel; an approximation)."""
    gain = st["F"] / st["L0"].clamp_min(cfg.eps_div)
    T = cfg.detail_k * st["sigma"].view(-1, 1, 1, 1) * gain
    d = st["R_start"] - gaussian_blur(st["R_start"], cfg.detail_sigma)
    return (R + torch.sign(d) * (d.abs() - T).clamp_min(0.0)).clamp(0.0, 1.0)


def add_cored_luma_detail(R: torch.Tensor, st: dict, cfg: Phase6Config) -> torch.Tensor:
    """Like add_cored_detail, but the detail is taken from the luma of R_start only (0.299 R + 0.587 G + 0.114 B) and added equally to the three channels,
    so no colour detail is added. Same threshold T = detail_k * sigma_hat * F / max(L0, eps_div) (conservative for luma: averaging lowers the noise)."""
    gain = st["F"] / st["L0"].clamp_min(cfg.eps_div)
    T = cfg.detail_k * st["sigma"].view(-1, 1, 1, 1) * gain
    y = luma_bt601(st["R_start"])
    d = y - gaussian_blur(y, cfg.detail_sigma)
    return (R + torch.sign(d) * (d.abs() - T).clamp_min(0.0)).clamp(0.0, 1.0)


class Phase6Net(nn.Module):
    def __init__(self, cfg: Phase6Config = None):
        super().__init__()
        self.cfg = cfg or Phase6Config()
        self.net = SmallUNet(self.cfg)

    def forward(self, image: torch.Tensor) -> dict:
        st = build_start(image, self.cfg)
        d = self.net(torch.cat([st["R_start"], st["L_start"]], dim=1))
        b = self.cfg.out_bound
        if b is not None:                                     # diagnostic switch: soft limit of the corrections to (-b, b), slope 1 at 0
            if b <= 0:
                raise ValueError("out_bound must be positive")
            d = b * torch.tanh(d / b)
        R = project_st(st["R_start"] + d[:, :3], 0.0, 1.0)
        L = project_st(st["L_start"] + d[:, 3:], 0.0, 1.0)
        return {**st, "R": R, "L": L, "dR": d[:, :3], "dL": d[:, 3:]}

    @torch.no_grad()
    def enhance(self, image: torch.Tensor) -> torch.Tensor:
        """The enhanced image is R, not R * L."""
        out = self(image)
        R = out["R"].clamp(0.0, 1.0)
        if self.cfg.out_exposure == "hold":
            R = exposure_hold(R, out["R_start"])               # first output step: the exposure is fixed before detail / colour steps
        elif self.cfg.out_exposure != "none":
            raise ValueError(f"unknown out_exposure {self.cfg.out_exposure!r} (use 'none' or 'hold')")
        if self.cfg.out_detail == "cored":
            R = add_cored_detail(R, out, self.cfg)             # detail first, then the colour step (the order that was measured)
        elif self.cfg.out_detail == "cored_luma":
            R = add_cored_luma_detail(R, out, self.cfg)
        elif self.cfg.out_detail != "none":
            raise ValueError(f"unknown out_detail {self.cfg.out_detail!r} (use 'none', 'cored' or 'cored_luma')")
        return color_balance(R, self.cfg.out_color_balance)


def forward_for_loss(model: "Phase6Net", image: torch.Tensor, generator=None) -> dict:
    """model(image); with cfg.consist also R of the noisy image (key "R_consist", trained through) for Loss 7. The clean R stays the detached target in the loss."""
    out = model(image)
    if model.cfg.consist:
        noisy = add_consist_noise(image, out["sigma"].detach(), model.cfg.consist_noise, generator)
        out["R_consist"] = model(noisy)["R"]
    return out
