"""
A7 (NOT IN PAPER): analytic initial illumination, no learned weights.

    maxrgb   : L0 = max(R, G, B)
    envelope : L0 = max( lowpass_db6_level_J( max(R, G, B) ), max(R, G, B) )

The db6 low-pass keeps only the level-J approximation (all detail bands set to zero) and is
computed with fixed filters in PyTorch, so pywt is not needed at train or test time.
It matches pywt.waverec2(approximation only) in the interior (max difference ~1e-6, checked);
near the image border it pads by replication instead of pywt's symmetric extension.

A plain low-pass of max-RGB is below max-RGB in about half the pixels, where R = I / L would exceed 1;
the envelope removes that.  The result is clamped from below by `floor` so L0 > 0.
"""

import torch
import torch.nn.functional as F

# pywt.Wavelet("db6").dec_lo (the reconstruction low-pass is its reverse)
_DB6_DEC_LO = [-0.0010773010853084796, 0.004777257510945511, 0.0005538422011614961,
               -0.03158203931748603, 0.027522865530305727, 0.09750160558732304,
               -0.12976686756726194, -0.22626469396543983, 0.31525035170919763,
               0.7511339080210954, 0.49462389039845306, 0.11154074335010947]
_PAD = len(_DB6_DEC_LO) - 2  # 10: padding that makes the interior match pywt

MODES = ("", "maxrgb", "envelope")


def _kernels(device, dtype):
    lo = torch.tensor(_DB6_DEC_LO, device=device, dtype=dtype)
    k_analysis = torch.outer(lo.flip(0), lo.flip(0))[None, None]
    rec = lo.flip(0)  # reconstruction low-pass = reverse of dec_lo
    k_synthesis = torch.outer(rec, rec)[None, None]
    return k_analysis, k_synthesis


def db6_lowpass(x: torch.Tensor, level: int) -> torch.Tensor:
    """Level-`level` db6 approximation of x (B, 1, H, W), reconstructed to (B, 1, H, W)."""
    if level < 1:
        raise ValueError("wavelet level must be >= 1")
    _, _, h, w = x.shape
    m = 2 ** level
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    ka, ks = _kernels(x.device, x.dtype)
    sizes, cur = [], x
    for _ in range(level):
        sizes.append(cur.shape[-2:])
        cur = F.conv2d(F.pad(cur, (_PAD,) * 4, mode="replicate"), ka, stride=2)
    for hh, ww in reversed(sizes):
        cur = F.conv_transpose2d(cur, ks, stride=2)[..., _PAD:_PAD + hh, _PAD:_PAD + ww]
    return cur[..., :h, :w]


@torch.no_grad()
def analytic_illumination(x: torch.Tensor, mode: str, level: int = 3, floor: float = 0.05) -> torch.Tensor:
    """x: (B, 3, H, W) in [0, 1]  ->  L0: (B, 1, H, W), >= floor."""
    mx = x.clamp(min=0.0).max(dim=1, keepdim=True).values
    if mode == "maxrgb":
        out = mx
    elif mode == "envelope":
        out = torch.maximum(db6_lowpass(mx, level), mx)
    else:
        raise ValueError(f"unknown analytic_L mode: {mode!r}")
    return out.clamp(min=floor)
