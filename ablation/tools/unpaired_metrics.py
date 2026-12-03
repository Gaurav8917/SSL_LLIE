"""
No-reference metrics of Table V of the S2UNet paper: NIQE, PI, BRISQUE (all lower = better)
and LOE (lower = better), for unpaired sets such as LIME, MEF, NPE, DICM, VV.

Usage (enhanced images and the original low-light images must share file names,
extensions may differ):

    pip install pyiqa
    python tools/unpaired_metrics.py --low_dir /kaggle/input/.../lime-lowlight \
        --enh_dir /kaggle/working/lime_A5 --name A5

Definitions follow the authors' released code (github.com/J-Liu-DL/S2UNet): NIQE, PI and BRISQUE from
pyiqa's default metrics on the enhanced image at its own size, averaged over images; LOE with --loe official.
NIQE, BRISQUE and PI come from pyiqa (PI = 0.5 * ((10 - Ma) + NIQE)).  With --loe wang, LOE follows Wang et al.,
"Naturalness preserved enhancement algorithm for non-uniform illumination images", TIP 2013:
both images are reduced to max-RGB lightness, resized so the short side is about 50 pixels,
and LOE is the mean over pixels of the number of pixel pairs whose lightness order differs
between the original and the enhanced image.
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def loe(original, enhanced, short_side=50, device="cpu", chunk=512):
    """Lightness order error of one image pair (arrays HxWx3 in [0, 1], same size)."""
    h, w = original.shape[:2]
    r = short_side / min(h, w)
    size = (max(1, round(h * r)), max(1, round(w * r)))            # (height, width)

    def lightness(x):
        v = torch.from_numpy(x.max(2)).to(device)[None, None]       # max-RGB, kept in float
        v = torch.nn.functional.interpolate(v, size=size, mode="bilinear",
                                            align_corners=False, antialias=True)
        return v.flatten()

    lo, le = lightness(original), lightness(enhanced)
    n = lo.numel()
    # RD(x) = sum_y XOR( L(x) >= L(y), Le(x) >= Le(y) );  LOE = mean_x RD(x).
    # Done in blocks of rows so that wide images do not need an n x n matrix at once.
    total = 0.0
    for i in range(0, n, chunk):
        o = lo[i:i + chunk, None] >= lo[None, :]
        e = le[i:i + chunk, None] >= le[None, :]
        total += float((o != e).sum())
    return total / n


def loe_official(original, enhanced, n=100):
    """LOE as computed in the authors' released eval_loe.py (J-Liu-DL/S2UNet).

    max-RGB of the 8-bit images, sampled on an n x n grid of rows/columns (nearest index, no
    resizing), then  mean over the n*n grid points of  #{ (r', c') : XOR(Lo >= Lo[r, c], Le >= Le[r, c]) }.
    The score is therefore on a scale of up to n*n = 10000, not the ~50 x 75 scale of Wang et al.
    """
    def grid(x):
        v = (x * 255).astype(np.uint8).max(2).astype(np.float32)
        h, w = v.shape
        rows = np.round(np.linspace(0, h - 1, n)).astype(int)
        cols = np.round(np.linspace(0, w - 1, n)).astype(int)
        return torch.from_numpy(v[np.ix_(rows, cols)]).flatten()
    lo, le = grid(original), grid(enhanced)
    total = 0.0
    for i in range(0, lo.numel(), 1000):
        o = lo[i:i + 1000, None] >= lo[None, :]
        e = le[i:i + 1000, None] >= le[None, :]
        total += float((o != e).sum())
    return total / lo.numel()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True, help="original low-light images (for LOE)")
    p.add_argument("--enh_dir", required=True, help="enhanced images")
    p.add_argument("--name", default="run")
    p.add_argument("--csv", default=None, help="optional per-image CSV")
    p.add_argument("--version", default="original", choices=["original", "matlab"],
                   help="NIQE / BRISQUE parameter set in pyiqa.  Default original = pyiqa's default 'niqe' / "
                        "'brisque', which is what the authors' released evaluate.py uses.  PI always uses "
                        "pyiqa's PI (0.5 * ((10 - NRQM) + NIQE)).")
    p.add_argument("--loe", default="official", choices=["official", "wang"],
                   help="official = the authors' eval_loe.py (100 x 100 grid, scale up to 10000); "
                        "wang = Wang et al. 2013 with the short side resized to 50")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    import pyiqa
    suffix = "_matlab" if a.version == "matlab" else ""
    niqe = pyiqa.create_metric("niqe" + suffix, device=a.device)
    brisque = pyiqa.create_metric("brisque" + suffix, device=a.device)
    pi = pyiqa.create_metric("pi", device=a.device)

    low = {os.path.splitext(f)[0]: os.path.join(a.low_dir, f)
           for f in os.listdir(a.low_dir) if f.lower().endswith(EXT)}
    rows = []
    for f in sorted(os.listdir(a.enh_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in EXT or stem not in low:
            continue
        enh = read_rgb(os.path.join(a.enh_dir, f))
        ori = read_rgb(low[stem])
        if ori.shape != enh.shape:                       # e.g. inference run with --size
            ori = np.asarray(Image.fromarray((ori * 255).astype(np.uint8)).resize(
                (enh.shape[1], enh.shape[0]), Image.BILINEAR), dtype=np.float32) / 255.0
        t = torch.from_numpy(enh).permute(2, 0, 1).unsqueeze(0).to(a.device)
        with torch.no_grad():
            rows.append((stem, float(niqe(t)), float(pi(t)), float(brisque(t)),
                         (loe_official(ori, enh) if a.loe == "official" else loe(ori, enh, device=a.device))))
    if not rows:
        raise SystemExit("No matching file names between --low_dir and --enh_dir")

    m = np.array([r[1:] for r in rows])
    bad = int((~np.isfinite(m)).any(1).sum())
    m[~np.isfinite(m)] = np.nan
    print(f"{a.name}: {len(rows)} images" + (f"  ({bad} with a non-finite score, left out of that metric's mean)" if bad else ""))
    print(f"(pyiqa, NIQE/BRISQUE version: {a.version})")
    print("NIQE %.3f   PI %.3f   BRISQUE %.3f   LOE %.2f   (all: lower is better)" % tuple(np.nanmean(m, 0)))
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "NIQE", "PI", "BRISQUE", "LOE"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
