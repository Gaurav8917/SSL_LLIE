"""Measurement only: at which SPATIAL FREQUENCY does the luma error of two outputs differ?
e = luma(output) - luma(reference) (BT.601, native size, as scored, 0-1 range). The mean of e is removed per image (that is the brightness offset; the rest is the spatial error).
e is split with Gaussian filters into bands (exact, because the filters are linear):
   high   e - G(1)e            (finest detail, noise)
   1-2    G(1)e - G(2)e
   2-4    G(2)e - G(4)e
   4-8    G(4)e - G(8)e
   8-16   G(8)e - G(16)e
   low    G(16)e - mean        (shading, large-scale tone)
The energy of each band is the mean of band^2, averaged over the images (the bands add up to the total spatial error exactly, up to the cross terms between bands, which are tiny).
  python -m phase6.diag_error_bands --dir_a <S2UNet out> --dir_b <our out> --high_dir .../eval15/high [--name_a S2UNet --name_b ours]"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SIG = (1, 2, 4, 8, 16)
BANDS = ("high (<1)", "1 - 2", "2 - 4", "4 - 8", "8 - 16", "low (>16)")


def _files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def luma(p):
    x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def band_energy(e):
    e = e - e.mean()
    g = [gaussian_filter(e, s, mode="reflect") for s in SIG]
    parts = [e - g[0]] + [g[i] - g[i + 1] for i in range(len(SIG) - 1)] + [g[-1]]
    return np.array([np.mean(p ** 2) for p in parts]), float(np.mean(e ** 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir_a", required=True)
    p.add_argument("--dir_b", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--name_a", default="S2UNet")
    p.add_argument("--name_b", default="ours")
    a = p.parse_args()
    fa, fb, fh = _files(a.dir_a), _files(a.dir_b), _files(a.high_dir)
    assert len(fa) == len(fb) == len(fh), "folder sizes differ"
    EA, EB, TA, TB, PI = [], [], [], [], []
    for x, y, h in zip(fa, fb, fh):
        r = luma(h)
        ea, ta = band_energy(luma(x) - r)
        eb, tb = band_energy(luma(y) - r)
        EA.append(ea); EB.append(eb); TA.append(ta); TB.append(tb); PI.append(os.path.basename(x))
    EA, EB = np.mean(EA, axis=0), np.mean(EB, axis=0)
    print(f"mean over {len(fa)} images of the energy (mean square) of the luma error per spatial-frequency band; the per-image mean is removed first")
    print(f"{'band (sigma, px)':18s} {a.name_a:>12s} {a.name_b:>12s} {a.name_b + ' - ' + a.name_a:>16s} {'share of the gap':>17s} {a.name_b + '/' + a.name_a:>10s}")
    gap = EB.sum() - EA.sum()
    for i, n in enumerate(BANDS):
        d = EB[i] - EA[i]
        print(f"{n:18s} {EA[i]:12.5f} {EB[i]:12.5f} {d:16.5f} {100 * d / gap if gap else float('nan'):16.1f}% {EB[i] / max(EA[i], 1e-12):10.2f}")
    print(f"{'sum of the bands':18s} {EA.sum():12.5f} {EB.sum():12.5f} {gap:16.5f}")
    print(f"{'total spatial MSE':18s} {np.mean(TA):12.5f} {np.mean(TB):12.5f}   (direct, per image mean removed)")
    print("share of each model's own error in the band:")
    for i, n in enumerate(BANDS):
        print(f"  {n:16s} {a.name_a} {100 * EA[i] / EA.sum():5.1f}%   {a.name_b} {100 * EB[i] / EB.sum():5.1f}%")


if __name__ == "__main__":
    main()
