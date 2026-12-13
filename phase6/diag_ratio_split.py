"""Measurement only (uses the reference): the large-scale luma error splits EXACTLY into (a) an error of the max-RGB channel (our anchor quantity) and (b) an error of the ratio q = luma / max-RGB
(how bright the colour is for a given max channel, i.e. regional colour/saturation).  All maps are low-passed (Gaussian sigma 16 px) first; Y = M*q.
  dY = Y_out - Y_ref = q_ref * dM + M_out * dq   (exact).  Per image (per-image mean of dY removed first, using the same mean for both terms): mean-square of dY, of the M term, of the q term, and 2*cross.
  python -m phase6.diag_ratio_split --high_dir .../eval15/high --dir_a <S2UNet out> --dir_b <our out> [--matched]"""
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


def maps(x):
    y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    return gaussian_filter(y, SIGMA, mode="reflect"), gaussian_filter(x.max(2), SIGMA, mode="reflect")


def split(out, ref):
    Yo, Mo = out
    Yr, Mr = ref
    qo, qr = Yo / np.maximum(Mo, 1e-4), Yr / np.maximum(Mr, 1e-4)
    tm, tq = qr * (Mo - Mr), Mo * (qo - qr)
    d = tm + tq
    mu = d.mean()
    tm0, tq0, d0 = tm - tm.mean(), tq - tq.mean(), d - mu
    return (d0 ** 2).mean(), (tm0 ** 2).mean(), (tq0 ** 2).mean(), 2 * (tm0 * tq0).mean()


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
            m = (0.299 * R[..., 0] + 0.587 * R[..., 1] + 0.114 * R[..., 2]).mean()
            la, lb = (0.299 * A[..., 0] + 0.587 * A[..., 1] + 0.114 * A[..., 2]).mean(), (0.299 * B[..., 0] + 0.587 * B[..., 1] + 0.114 * B[..., 2]).mean()
            A, B = np.clip(A * m / max(la, 1e-6), 0, 1), np.clip(B * m / max(lb, 1e-6), 0, 1)
        r = maps(R)
        rows.append((os.path.basename(h), split(maps(A), r), split(maps(B), r)))
    print(f"exact split of the low-pass luma error (sigma {SIGMA}): total = M term (max-RGB error) + q term (luma/max ratio error) + cross" + ("; matched" if a.matched else ""))
    print(f"{'image':10s} | {'total':>8s} {'M term':>8s} {'q term':>8s} {'cross':>8s}  [{a.name_a}] | {'total':>8s} {'M term':>8s} {'q term':>8s} {'cross':>8s}  [{a.name_b}]")
    for n, sa, sb in rows:
        print(f"{n:10s} | " + " ".join(f"{v:8.5f}" for v in sa) + "  | " + " ".join(f"{v:8.5f}" for v in sb))
    ma, mb = np.mean([r[1] for r in rows], axis=0), np.mean([r[2] for r in rows], axis=0)
    print(f"{'MEAN':10s} | " + " ".join(f"{v:8.5f}" for v in ma) + "  | " + " ".join(f"{v:8.5f}" for v in mb))
    g = mb - ma
    print(f"gap (ours - S2UNet) total {g[0]:.5f}: M term {g[1]:.5f} ({100 * g[1] / g[0]:.0f}%), q term {g[2]:.5f} ({100 * g[2] / g[0]:.0f}%), cross {g[3]:.5f} ({100 * g[3] / g[0]:.0f}%)")


if __name__ == "__main__":
    main()
