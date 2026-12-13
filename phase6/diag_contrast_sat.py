"""Measurement only: is our output flatter (lower contrast) or less saturated than S2UNet's / the reference's?
Per image and averaged over the images, for input / folder A / folder B / reference (native size):
  saturation   mean HSV saturation  S = (max - min) / max   (over pixels with max > 0.02)
  contrast     standard deviation of the BT.601 luma over the whole image
  local        mean over the image of the standard deviation of the luma in 15x15 windows (local contrast)
The reference is only a scale; nothing is chosen from it.
  python -m phase6.diag_contrast_sat --dir_a <S2UNet out> --dir_b <our out> --low_dir .../eval15/low --high_dir .../eval15/high"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def _load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def stats(x):
    mx, mn = x.max(-1), x.min(-1)
    m = mx > 0.02
    sat = float(((mx - mn)[m] / mx[m]).mean())
    Y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    loc = float(np.sqrt(np.maximum(uniform_filter(Y ** 2, 15) - uniform_filter(Y, 15) ** 2, 0)).mean())
    return sat, float(Y.std()), loc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir_a", required=True)
    p.add_argument("--dir_b", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--name_a", default="S2UNet")
    p.add_argument("--name_b", default="ours")
    a = p.parse_args()
    cols = (("input", a.low_dir), (a.name_a, a.dir_a), (a.name_b, a.dir_b), ("reference", a.high_dir))
    fs = [_files(d) for _, d in cols]
    assert len({len(f) for f in fs}) == 1, "folder sizes differ"
    tab = {n: [] for n, _ in cols}
    print(f"{'image':10s} " + " | ".join(f"{n[:9]:>9s} sat  contr  local" for n, _ in cols))
    for i in range(len(fs[0])):
        row = []
        for (n, _), f in zip(cols, fs):
            s = stats(_load(f[i])); tab[n].append(s); row.append(f"{s[0]:9.3f}      {s[1]:.3f}  {s[2]:.3f}")
        print(f"{os.path.basename(fs[0][i]):10s} " + " | ".join(row))
    print("\nmean over the images (saturation | global contrast | local contrast), and the ratio to the reference:")
    ref = np.mean(tab["reference"], axis=0)
    for n, _ in cols:
        m = np.mean(tab[n], axis=0)
        print(f"  {n:10s} {m[0]:.3f} {m[1]:.3f} {m[2]:.3f}   ratio to reference: {m[0] / ref[0]:.2f} {m[1] / ref[1]:.2f} {m[2] / ref[2]:.2f}")


if __name__ == "__main__":
    main()
