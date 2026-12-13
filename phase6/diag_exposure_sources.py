"""Measurement only: does the exposure of the S2UNet output follow a reference-free exposure target built from the INPUT?
For every image (native size), mean max-RGB (the scale of the targets F) of:
   F_arctan  our exposure target          F_he  the histogram-equalisation target (the paper's anchor)
   S2UNet / ours: mean max-RGB of the enhanced output images (folders), and for the reference (print only).
Then the Pearson correlation over the images between each output and each target, and between the outputs.
The reference is printed for orientation; no number is chosen from it.
  python -m phase6.diag_exposure_sources --dir_a <S2UNet out> --dir_b <our out> --low_dir .../eval15/low --high_dir .../eval15/high"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from . import _BASE  # noqa: F401
from .config import Phase6Config
from .prep import build_start

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def _load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir_a", required=True)
    p.add_argument("--dir_b", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--name_a", default="S2UNet")
    p.add_argument("--name_b", default="ours")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    fa, fb, fl, fh = _files(a.dir_a), _files(a.dir_b), _files(a.low_dir), _files(a.high_dir)
    cfgs = {t: Phase6Config(target=t) for t in ("arctan", "he")}
    cols = {k: [] for k in ("input", "F_arctan", "F_he", a.name_a, a.name_b, "reference")}
    print(f"{'image':10s} {'input':>7s} {'F_arctan':>9s} {'F_he':>7s} {a.name_a[:8]:>9s} {a.name_b[:8]:>9s} {'ref':>7s}   (mean max-RGB)")
    for pa, pb, pl, ph in zip(fa, fb, fl, fh):
        low = _load(pl)
        x = torch.from_numpy(low).permute(2, 0, 1).unsqueeze(0).to(a.device)
        with torch.no_grad():
            F = {t: build_start(x, c)["F"].float().mean().item() for t, c in cfgs.items()}
        mx = lambda arr: float(arr.max(axis=2).mean())
        row = {"input": mx(low), "F_arctan": F["arctan"], "F_he": F["he"], a.name_a: mx(_load(pa)), a.name_b: mx(_load(pb)), "reference": mx(_load(ph))}
        for k, v in row.items():
            cols[k].append(v)
        print(f"{os.path.basename(pa):10s} {row['input']:7.3f} {row['F_arctan']:9.3f} {row['F_he']:7.3f} {row[a.name_a]:9.3f} {row[a.name_b]:9.3f} {row['reference']:7.3f}")
    A = {k: np.array(v) for k, v in cols.items()}
    print("\nspread over the images (std of the mean max-RGB): " + " | ".join(f"{k} {A[k].std():.3f}" for k in A))
    print("Pearson correlation over the images:")
    for out in (a.name_a, a.name_b):
        print("  " + out.ljust(8) + " vs " + " | ".join(f"{k} {np.corrcoef(A[out], A[k])[0, 1]:+.2f}" for k in ("input", "F_arctan", "F_he")))
    print(f"  {a.name_a} vs {a.name_b}: {np.corrcoef(A[a.name_a], A[a.name_b])[0, 1]:+.2f}   (reference vs {a.name_a}: {np.corrcoef(A['reference'], A[a.name_a])[0, 1]:+.2f}, vs {a.name_b}: {np.corrcoef(A['reference'], A[a.name_b])[0, 1]:+.2f})")


if __name__ == "__main__":
    main()
