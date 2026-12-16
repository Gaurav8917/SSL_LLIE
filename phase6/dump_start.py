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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--target", default="arctan")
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
            if a.pointwise:
                R = (st["R0"] * ((2.0 / math.pi) * torch.atan(st["psi"].view(-1, 1, 1, 1) * st["L0"]))).squeeze(0).clamp(0, 1)
            else:
                R = st["R_start"].squeeze(0).clamp(0, 1)
            Image.fromarray((R.numpy() * 255.0).clip(0, 255).astype("uint8").transpose(1, 2, 0)).save(os.path.join(a.out_dir, f))
            n += 1
    print(f"wrote {n} start-state images to {a.out_dir}")


if __name__ == "__main__":
    main()
