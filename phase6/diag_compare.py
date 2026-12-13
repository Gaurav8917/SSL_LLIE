"""Measurement only: compare two folders of enhanced images (A = e.g. the authors' S2UNet outputs, B = ours) on the same low/high pairs, native size.
The reference only scores / sets the scale; nothing is chosen from it.
Per image: PSNR(RGB) of A and B, mean BT.601 luma of input / A / B / reference.
Summary: (1) exposure: mean |error of the image mean|, images brighter than the reference.
         (2) exact colour-error split in the orthonormal basis A=(R+G+B)/sqrt3, C1=(R-B)/sqrt2, C2=(R-2G+B)/sqrt6: per-image offset (mean^2) and spatial (variance) energy, achromatic and chroma.
         (3) luma gradient (|diff to right + lower neighbour|), every gradient divided by its image's mean luma, as a ratio to the reference, in bands of the reference's own gradient size
             (below its median, median-90th percentile, 90th-99th, above 99th), plus the share of the mean absolute error that lies in each band.
  python -m phase6.diag_compare --dir_a <authors out> --dir_b <our out> --low_dir .../eval15/low --high_dir .../eval15/high [--name_a S2UNet --name_b ours]"""
import argparse
import os

import numpy as np
from PIL import Image

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def _load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def _luma(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def _split(err):
    """err (H,W,3) = enhanced - reference. Exact split in the orthonormal basis; returns energies (mean over pixels of the squared coefficient)."""
    e = {"A": err.sum(-1) / np.sqrt(3), "C1": (err[..., 0] - err[..., 2]) / np.sqrt(2), "C2": (err[..., 0] - 2 * err[..., 1] + err[..., 2]) / np.sqrt(6)}
    return {k: (v.mean() ** 2, v.var()) for k, v in e.items()}          # (offset, spatial)


def _grad(Y):
    return np.abs(Y[:, 1:] - Y[:, :-1])[:-1, :], np.abs(Y[1:, :] - Y[:-1, :])[:, :-1]      # cropped to the same (H-1, W-1) grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir_a", required=True)
    p.add_argument("--dir_b", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--name_a", default="A")
    p.add_argument("--name_b", default="B")
    a = p.parse_args()
    fa, fb, fl, fh = _files(a.dir_a), _files(a.dir_b), _files(a.low_dir), _files(a.high_dir)
    if not (len(fa) == len(fb) == len(fl) == len(fh)):
        raise RuntimeError(f"folder sizes differ: {len(fa)} {len(fb)} {len(fl)} {len(fh)}")
    names = (a.name_a, a.name_b)
    rows = {n: [] for n in names}
    en = {n: {"A": np.zeros(2), "C1": np.zeros(2), "C2": np.zeros(2)} for n in names}
    gr = {n: np.zeros((4, 2)) for n in names}        # per band: sum of normalised gradient of the output, of the reference
    ab = {n: np.zeros(4) for n in names}              # per band: sum of |luma error| (normalised by nothing, plain)
    print(f"{'image':10s} {'input':>6s} {names[0][:8]:>9s} {names[1][:8]:>9s} {'ref':>6s} | PSNR {names[0][:8]:>8s} {names[1][:8]:>8s}")
    for pa, pb, pl, ph in zip(fa, fb, fl, fh):
        low, hi = _load(pl), _load(ph)
        ys = {"in": _luma(low).mean(), "ref": _luma(hi).mean()}
        ps = {}
        Yh = _luma(hi)
        gx, gy = _grad(Yh)
        edges = np.percentile(np.concatenate([gx.ravel(), gy.ravel()]), [50, 90, 99])
        for n, path in zip(names, (pa, pb)):
            out = _load(path)
            assert out.shape == hi.shape, f"{path}: {out.shape} vs {hi.shape}"
            ys[n] = _luma(out).mean()
            ps[n] = 10 * np.log10(1.0 / np.mean((out - hi) ** 2))
            rows[n].append((ys[n] - ys["ref"], ps[n]))
            for k, (o, s) in _split(out - hi).items():
                en[n][k] += np.array([o, s]) / len(fa)
            Yo = _luma(out)
            og, rg = _grad(Yo), (gx, gy)
            eo = (np.abs(Yo[:, 1:] - Yh[:, 1:]))[:-1, :]                     # luma error on the same grid (for the error share)
            for d in range(2):
                g_o, g_r = og[d] / max(ys[n], 1e-6), rg[d] / max(ys["ref"], 1e-6)
                band = np.digitize(rg[d], edges)                               # 0..3
                for b in range(4):
                    m = band == b
                    gr[n][b] += np.array([g_o[m].sum(), g_r[m].sum()])
                    if d == 0:
                        ab[n][b] += eo[m].sum()
        print(f"{os.path.basename(pa):10s} {ys['in']:6.3f} {ys[names[0]]:9.3f} {ys[names[1]]:9.3f} {ys['ref']:6.3f} |      {ps[names[0]]:8.2f} {ps[names[1]]:8.2f}")
    print("\n(1) EXPOSURE (mean luma of the output minus the reference):")
    for n in names:
        d = np.array([r[0] for r in rows[n]])
        print(f"  {n:10s} mean {d.mean():+.4f} | mean |error| {np.abs(d).mean():.4f} | brighter than reference {int((d > 0).sum())}/{len(d)} | mean PSNR(RGB) of the per-image values {np.mean([r[1] for r in rows[n]]):.3f}")
    print("\n(2) COLOUR-ERROR SPLIT (mean over images of the energy; achromatic = A, chroma = C1 + C2):")
    for n in names:
        tot = sum(v.sum() for v in en[n].values())
        s = lambda k, j: en[n][k][j] / tot * 100
        print(f"  {n:10s} total energy {tot:.5f} | A offset {s('A', 0):5.1f}% A spatial {s('A', 1):5.1f}% | chroma offset {s('C1', 0) + s('C2', 0):5.1f}% chroma spatial {s('C1', 1) + s('C2', 1):5.1f}%")
    print("\n(3) LUMA GRADIENT, normalised by the image's mean luma, as a ratio to the reference, in bands of the reference's gradient size:")
    lab = ("below median", "median - 90%", "90% - 99%", "above 99%")
    for b in range(4):
        print(f"  {lab[b]:14s} " + " | ".join(f"{n} {gr[n][b][0] / max(gr[n][b][1], 1e-12):.3f}" for n in names))
    print("   share of the mean absolute luma error (horizontal pairs) lying in each band:")
    for b in range(4):
        print(f"  {lab[b]:14s} " + " | ".join(f"{n} {ab[n][b] / max(ab[n].sum(), 1e-12) * 100:5.1f}%" for n in names))


if __name__ == "__main__":
    main()
