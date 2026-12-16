"""Measurement only, reference-free: write the START state R_start (before the network) of every image of a folder as 8-bit PNG, saved exactly like the authors' test.py (truncation after *255).
R_start = clamp(R0 * F) is what a fresh model outputs (its last conv is zero-initialised); with exposure hold the hold factor is 1, so nothing else is applied.
  python -m phase6.dump_start --low_dir .../eval15/low --out_dir <dir> [--target arctan]"""
import argparse
import math
import os

import numpy as np
import torch
from PIL import Image

from .config import Phase6Config
from .prep import build_start

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _blur(x, sigma):
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=x.dtype)
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2)); k = k / k.sum()
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1); ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = torch.nn.functional.pad(x, (r, r, 0, 0), mode="reflect")
    x = torch.nn.functional.conv2d(x, kx, groups=c)
    x = torch.nn.functional.pad(x, (0, 0, r, r), mode="reflect")
    return torch.nn.functional.conv2d(x, ky, groups=c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--target", default="arctan")
    p.add_argument("--multiply_L", action="store_true", help="write clamp(R_start * L_start) instead of R_start")
    p.add_argument("--chroma_blur", type=float, default=0.0, help="test variant: Gaussian blur (sigma in pixels) of the colour ratios R0 only, then renormalised so the max channel is 1; the brightness (F) is untouched")
    p.add_argument("--pointwise", action="store_true", help="test variant: apply the same curve to L0 itself (F = 2/pi atan(psi*L0)) instead of to the bilateral-smoothed L_s, so no detail of L0 is removed")
    a = p.parse_args()
    cfg = Phase6Config(target=a.target)
    os.makedirs(a.out_dir, exist_ok=True)
    n = 0
    with torch.no_grad():
        for f in sorted(os.listdir(a.low_dir)):
            if not f.lower().endswith(EXT):
                continue
            x = torch.from_numpy(np.asarray(Image.open(os.path.join(a.low_dir, f)).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            st = build_start(x, cfg)
            R0 = st["R0"]
            if a.chroma_blur > 0:
                R0 = _blur(R0, a.chroma_blur)
                R0 = R0 / R0.amax(dim=1, keepdim=True).clamp_min(1e-4)
            F = (2.0 / math.pi) * torch.atan(st["psi"].view(-1, 1, 1, 1) * st["L0"]) if a.pointwise else st["F"]
            R = (R0 * F).clamp(0, 1)
            if a.multiply_L:
                R = R * (st["L0"] / F.clamp_min(cfg.eps_div)).clamp(0, 1)
            R = R.squeeze(0)
            Image.fromarray((R.numpy() * 255.0).clip(0, 255).astype("uint8").transpose(1, 2, 0)).save(os.path.join(a.out_dir, f))
            n += 1
    print(f"wrote {n} start-state images to {a.out_dir}")


if __name__ == "__main__":
    main()
