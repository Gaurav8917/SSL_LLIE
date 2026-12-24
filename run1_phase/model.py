"""The network: a small U-Net (128,872 parameters) that predicts corrections (dR, dL) on top of the start state.
    R = clamp(R_start + dR),  L = clamp(L_start + dL)  (straight-through clamp)
The last convolution is zero-initialised, so a fresh model outputs exactly R_start. The enhanced image is R (never R * L)."""
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .clean import clean_input
from .config import Config
from .prep import build_start


def project_st(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Straight-through clamp: forward value = clamp(x, lo, hi); gradient = identity, so training never gets stuck at the borders."""
    return x.clamp(lo, hi).detach() + (x - x.detach())


class ResBlock(nn.Module):
    """x + conv(LeakyReLU(conv(x)))."""
    def __init__(self, c: int, slope: float):
        super().__init__()
        self.a, self.b, self.act = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1), nn.LeakyReLU(slope)

    def forward(self, x):
        return x + self.b(self.act(self.a(x)))


class SmallUNet(nn.Module):
    """Input (R_start, L_start) = 4 channels, output (dR, dL) = 4 channels. Any image size works (padded inside, cropped back)."""
    def __init__(self, cfg: Config, cin: int = 4, cout: int = 4):
        super().__init__()
        ch = [cfg.base_ch * 2 ** i for i in range(cfg.levels)]
        s = cfg.slope
        self.n_down = cfg.levels - 1
        self.inc = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.enc = nn.ModuleList([nn.Sequential(*[ResBlock(c, s) for _ in range(cfg.res_per_level)]) for c in ch])
        self.down = nn.ModuleList([nn.Conv2d(ch[i], ch[i + 1], 3, stride=2, padding=1) for i in range(self.n_down)])
        self.bot = nn.Sequential(*[ResBlock(ch[-1], s) for _ in range(cfg.res_bottleneck)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(self.n_down)])
        self.fuse = nn.ModuleList([nn.Conv2d(2 * ch[i], ch[i], 3, padding=1) for i in range(self.n_down)])
        self.out = nn.Conv2d(ch[0], cout, 3, padding=1)
        nn.init.zeros_(self.out.weight)        # start exactly at the start state
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h, w = x.shape[-2:]
        m = 2 ** self.n_down
        ph, pw = (-h) % m, (-w) % m
        if ph or pw:                           # pad to a multiple of 2^(levels-1)
            x = Fn.pad(x, (0, pw, 0, ph), mode="replicate")
        x, skips = self.inc(x), []
        for i, e in enumerate(self.enc):       # encoder
            x = e(x)
            if i < self.n_down:
                skips.append(x)
                x = self.down[i](x)
        x = self.bot(x)                        # bottleneck
        for i in reversed(range(self.n_down)):  # decoder with skip connections
            x = self.fuse[i](torch.cat([self.up[i](x), skips[i]], dim=1))
        return self.out(x)[..., :h, :w]


def luma_bt601(x: torch.Tensor) -> torch.Tensor:
    """Luma 0.299 R + 0.587 G + 0.114 B of (N,3,H,W)."""
    return 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def exposure_hold(R: torch.Tensor, R_start: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Output step, per image: scale R so its mean luma equals the mean luma of R_start, then clamp to [0,1]. No reference, no parameter."""
    ys = luma_bt601(R_start.clamp(0.0, 1.0)).mean(dim=(1, 2, 3), keepdim=True)
    y = luma_bt601(R).mean(dim=(1, 2, 3), keepdim=True).clamp_min(eps)
    return (R * (ys / y)).clamp(0.0, 1.0)


class Phase6Net(nn.Module):
    def __init__(self, cfg: Config = None):
        super().__init__()
        self.cfg = cfg or Config()
        self.net = SmallUNet(self.cfg)         # same name as in fixing_model_phase, so its checkpoints can be loaded

    def forward(self, image: torch.Tensor) -> dict:
        """image = CLEANED image J. Start state + network. Returns every start-state term plus R, L, dR, dL."""
        st = build_start(image, self.cfg)
        d = self.net(torch.cat([st["R_start"], st["L_start"]], dim=1))
        R = project_st(st["R_start"] + d[:, :3], 0.0, 1.0)
        L = project_st(st["L_start"] + d[:, 3:], 0.0, 1.0)
        return {**st, "R": R, "L": L, "dR": d[:, :3], "dL": d[:, 3:]}

    @torch.no_grad()
    def enhance(self, image: torch.Tensor) -> torch.Tensor:
        """Dark input I (native size) -> final image: wavelet cleaning, start state, network, exposure hold."""
        out = self(clean_input(image, self.cfg))
        return exposure_hold(out["R"].clamp(0.0, 1.0), out["R_start"])
