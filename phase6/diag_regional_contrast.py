"""Measurement only (uses the reference): is the large-scale error a COMPRESSION of regional contrast, and is it in luma only or also in the max-RGB channel (our anchor quantity)?
Per image, both low-passed (Gaussian sigma 16 px): regression slope of (output) on (reference) inside the image, and the correlation. slope < 1 = bright regions too dark and dark regions too bright
(regional contrast compressed); slope 1 = right. Computed for luma (BT.601) and for max-RGB. Also the low-pass error energy (per-image mean removed) of both quantities.
  python -m phase6.diag_regional_contrast --high_dir .../eval15/high --dir_a <S2UNet out> --dir_b <our out> [--matched]"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SIGMA = 16


def _files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def luma(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def stats(out, ref):
    o, r = gaussian_filter(out, SIGMA, mode="reflect").ravel(), gaussian_filter(ref, SIGMA, mode="reflect").ravel()
    o0, r0 = o - o.mean(), r - r.mean()
    slope = (o0 * r0).sum() / max((r0 ** 2).sum(), 1e-12)
    corr = (o0 * r0).sum() / max(np.sqrt((o0 ** 2).sum() * (r0 ** 2).sum()), 1e-12)
    return slope, corr, ((o0 - r0) ** 2).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--high_dir", required=True)
    p.add_argument("--dir_a", required=True)
    p.add_argument("--dir_b", required=True)
    p.add_argument("--name_a", default="S2UNet")
    p.add_argument("--name_b", default="ours")
    p.add_argument("--matched", action="store_true")
    a = p.parse_args()
    fh, fa, fb = _files(a.high_dir), _files(a.dir_a), _files(a.dir_b)
    assert len(fh) == len(fa) == len(fb), "folder sizes differ"
    rows = []
    for h, x, y in zip(fh, fa, fb):
        R, A, B = rgb(h), rgb(x), rgb(y)
        if a.matched:
            m = luma(R).mean()
            A, B = np.clip(A * m / max(luma(A).mean(), 1e-6), 0, 1), np.clip(B * m / max(luma(B).mean(), 1e-6), 0, 1)
        rows.append((os.path.basename(h), stats(luma(A), luma(R)), stats(luma(B), luma(R)), stats(A.max(2), R.max(2)), stats(B.max(2), R.max(2))))
    print(f"slope of low-pass output vs low-pass reference inside each image (1 = right, <1 = regional contrast compressed); corr; error energy. sigma {SIGMA}" + ("; matched" if a.matched else ""))
    print(f"{'image':10s} | luma slope {a.name_a:>7s} {a.name_b:>7s} | corr {a.name_a:>7s} {a.name_b:>7s} | max-RGB slope {a.name_a:>7s} {a.name_b:>7s} | energy luma {a.name_a:>7s} {a.name_b:>7s} | energy maxRGB {a.name_a:>7s} {a.name_b:>7s}")
    for n, la, lb, ma, mb in rows:
        print(f"{n:10s} | {'':10s} {la[0]:7.2f} {lb[0]:7.2f} | {'':4s} {la[1]:7.2f} {lb[1]:7.2f} | {'':13s} {ma[0]:7.2f} {mb[0]:7.2f} | {'':11s} {la[2]:7.5f} {lb[2]:7.5f} | {'':13s} {ma[2]:7.5f} {mb[2]:7.5f}")
    mean = lambda k, j: np.mean([r[k][j] for r in rows])
    print(f"MEAN       | luma slope {mean(1, 0):.3f} {mean(2, 0):.3f} | corr {mean(1, 1):.3f} {mean(2, 1):.3f} | max-RGB slope {mean(3, 0):.3f} {mean(4, 0):.3f} | energy luma {mean(1, 2):.5f} {mean(2, 2):.5f} | energy maxRGB {mean(3, 2):.5f} {mean(4, 2):.5f}")
    gap = [r[2][2] - r[1][2] for r in rows]
    top = np.argsort(gap)[::-1][:5]
    print("5 images with the largest luma gap: " + ", ".join(f"{rows[i][0]} (slope {rows[i][1][0]:.2f} | {rows[i][2][0]:.2f})" for i in top))


if __name__ == "__main__":
    main()
