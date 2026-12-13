"""Measurement only: at which SPATIAL FREQUENCY does the luma error of two outputs differ?
e = luma(output) - luma(reference) (BT.601, native size, as scored, 0-1 range). The mean of e is removed per image (that is the brightness offset; the rest is the spatial error).
The power spectrum of e is split into radial bands by spatial period (pixels per cycle), using the 2-D FFT. By Parseval the band energies add up to the mean of e^2 EXACTLY:
   period < 4 px     finest detail and noise
   4 - 8 px
   8 - 16 px
   16 - 32 px
   > 32 px           shading, large-scale tone (the mean itself, the brightness offset, is removed first)
The energy of a band is the share of the mean of e^2 that lies in it, averaged over the images.
  python -m phase6.diag_error_bands --dir_a <S2UNet out> --dir_b <our out> --high_dir .../eval15/high [--name_a S2UNet --name_b ours]"""
import argparse
import os

import numpy as np
from PIL import Image

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
EDGES = (1 / 4, 1 / 8, 1 / 16, 1 / 32)                       # radial frequency (cycles / pixel) between the bands
BANDS = ("period < 4 px", "4 - 8 px", "8 - 16 px", "16 - 32 px", "> 32 px")


def _files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def luma(p):
    x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def band_energy(e):
    e = e - e.mean()
    h, w = e.shape
    P = np.abs(np.fft.fft2(e)) ** 2 / (h * w) ** 2                # sums to mean(e^2) (Parseval)
    f = np.sqrt(np.fft.fftfreq(h)[:, None] ** 2 + np.fft.fftfreq(w)[None, :] ** 2)
    idx = np.digitize(f, [EDGES[3], EDGES[2], EDGES[1], EDGES[0]])   # 0 = longest periods ... 4 = shortest
    parts = [P[idx == k].sum() for k in (4, 3, 2, 1, 0)]
    return np.array(parts), float(np.mean(e ** 2))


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
    print(f"{'band (period)':18s} {a.name_a:>12s} {a.name_b:>12s} {a.name_b + ' - ' + a.name_a:>16s} {'share of the gap':>17s} {a.name_b + '/' + a.name_a:>10s}")
    gap = EB.sum() - EA.sum()
    for i, n in enumerate(BANDS):
        d = EB[i] - EA[i]
        print(f"{n:18s} {EA[i]:12.5f} {EB[i]:12.5f} {d:16.5f} {100 * d / gap if gap else float('nan'):16.1f}% {EB[i] / max(EA[i], 1e-12):10.2f}")
    print(f"{'sum of the bands':18s} {EA.sum():12.5f} {EB.sum():12.5f} {gap:16.5f}")
    print(f"{'total spatial MSE':18s} {np.mean(TA):12.5f} {np.mean(TB):12.5f}   (direct, per image mean removed; must equal the sum of the bands)")
    print("share of each model's own error in the band:")
    for i, n in enumerate(BANDS):
        print(f"  {n:16s} {a.name_a} {100 * EA[i] / EA.sum():5.1f}%   {a.name_b} {100 * EB[i] / EB.sum():5.1f}%")


if __name__ == "__main__":
    main()
