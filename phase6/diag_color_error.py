"""Diagnostic only (uses the reference; nothing is chosen from it): where does the RGB error sit - in brightness or in colour?
Orthonormal opponent basis (so the squared error splits EXACTLY, no cross terms):
   A  = (R + G + B) / sqrt(3)            achromatic
   C1 = (R - B) / sqrt(2)                chroma 1
   C2 = (R - 2G + B) / sqrt(6)           chroma 2
Error e = output - reference per pixel. For each component k: total energy = mean(e_k^2) = (per-image mean)^2 [a global offset, a "cast"] + variance [spatial].
Shares are of the total energy sum_k mean(e_k^2) = sum over the three RGB channels of the MSE. PSNR(RGB) = 10 log10(1 / (that / 3)).
"If removed" = the PSNR(RGB) you would get if that part of the error were exactly zero (a what-if, not something we can do without the reference).
Computed on the images the way evaluate.py reads them. Rows: R_start (no network) and the trained model.
  python -m phase6.diag_color_error --checkpoint <run>/last.pth --low_dir .../eval15/low --high_dir .../eval15/high [--size 0]"""
import argparse
import json
import math
import os

import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402

from .config import Phase6Config
from .model import Phase6Net
from .prep import build_start

U = torch.tensor([[1 / math.sqrt(3)] * 3, [1 / math.sqrt(2), 0.0, -1 / math.sqrt(2)], [1 / math.sqrt(6), -2 / math.sqrt(6), 1 / math.sqrt(6)]])
NAMES = ("achromatic", "chroma 1 (R-B)", "chroma 2 (R-2G+B)")


def parts(out, ref):
    """(3 components) x (offset energy, spatial energy) for one image, shape (3, 2)."""
    e = (out - ref)[0]                                                    # (3, H, W)
    c = torch.einsum("kc,chw->khw", U.to(e), e)
    off = c.mean(dim=(1, 2)) ** 2
    tot = (c ** 2).mean(dim=(1, 2))
    return torch.stack([off, tot - off], dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase6"])
    dev = torch.device(a.device)
    model = Phase6Net(cfg).to(dev)
    model.load_state_dict(torch.load(a.checkpoint, map_location=dev)["model"])
    model.eval()
    acc = {"R_start": torch.zeros(3, 2), "trained model": torch.zeros(3, 2)}
    n = 0
    with torch.no_grad():
        for batch in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
            low, high = batch["low"].to(dev), batch["high"].to(dev)
            acc["R_start"] += parts(build_start(low, cfg)["R_start"].clamp(0, 1), high).cpu()
            acc["trained model"] += parts(model.enhance(low).clamp(0, 1), high).cpu()
            n += 1
    for name, t in acc.items():
        t = t / n                                                         # mean over images of the per-image energies
        total = float(t.sum())
        psnr = lambda e: 10 * math.log10(1.0 / max(e / 3.0, 1e-12))
        print(f"\n{name}: total error energy {total:.5f}  -> PSNR(RGB) of the mean energy {psnr(total):.2f} dB  ({n} images; mean of per-image energies, not the mean of per-image PSNR)")
        print(f"  {'component':20s} {'offset share':>13s} {'spatial share':>14s}   PSNR if offset removed / if spatial removed / if both removed")
        for k in range(3):
            o, s = float(t[k, 0]), float(t[k, 1])
            print(f"  {NAMES[k]:20s} {o / total * 100:12.1f}% {s / total * 100:13.1f}%   {psnr(total - o):.2f} / {psnr(total - s):.2f} / {psnr(total - o - s):.2f}")
        ach, chr_ = float(t[0].sum()), float(t[1:].sum())
        print(f"  achromatic total {ach / total * 100:.1f}% | chroma total {chr_ / total * 100:.1f}%  (chroma offsets alone {float(t[1:, 0].sum()) / total * 100:.1f}%)")


if __name__ == "__main__":
    main()
