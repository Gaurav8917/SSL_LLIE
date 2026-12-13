"""Measurement only: is the LARGE-SCALE luma error (period > 32 px, where the whole gap to S2UNet lies) a systematic function of the input's regional brightness?
All luma maps (BT.601, native size) are low-passed with a Gaussian of sigma 16 px (this removes detail, keeps shading). Per image, the pixels are split into 8 equal-size
bins by the input's low-passed luma (darkest region ... brightest region). In every bin: the mean low-passed luma of the input, the reference, S2UNet and ours, and the mean SIGNED
error (output - reference) of S2UNet and of ours. Then averaged over the images (every image counts the same). Also per image: the energy of the low-passed error
(per-image mean removed) for both, to see which images carry it.   The reference only scores.
  python -m phase6.diag_tone_curve --low_dir .../eval15/low --high_dir .../eval15/high --dir_a <S2UNet out> --dir_b <our out> [--matched]
--matched: before everything, every output is scaled so that its mean luma equals the reference's (the exposure oracle, diagnostic only); use it on the original output folders."""
import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
NB = 8
SIGMA = 16


def _files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def luma(p):
    x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--dir_a", required=True)
    p.add_argument("--dir_b", required=True)
    p.add_argument("--name_a", default="S2UNet")
    p.add_argument("--name_b", default="ours")
    p.add_argument("--matched", action="store_true")
    a = p.parse_args()
    fl, fh, fa, fb = _files(a.low_dir), _files(a.high_dir), _files(a.dir_a), _files(a.dir_b)
    assert len(fl) == len(fh) == len(fa) == len(fb), "folder sizes differ"
    acc = {k: [] for k in ("in", "ref", "a", "b", "ea", "eb", "enA", "enB")}
    per = []
    for l, h, x, y in zip(fl, fh, fa, fb):
        Yi, Yr, Ya, Yb = luma(l), luma(h), luma(x), luma(y)
        if a.matched:
            Ya, Yb = Ya * Yr.mean() / max(Ya.mean(), 1e-6), Yb * Yr.mean() / max(Yb.mean(), 1e-6)
        Li, Lr, La, Lb = (gaussian_filter(t, SIGMA, mode="reflect") for t in (Yi, Yr, Ya, Yb))
        order = np.argsort(Li.ravel(), kind="stable")
        bins = np.array_split(order, NB)
        ea, eb = La - Lr, Lb - Lr
        acc["in"].append([Li.ravel()[b].mean() for b in bins]); acc["ref"].append([Lr.ravel()[b].mean() for b in bins])
        acc["a"].append([La.ravel()[b].mean() for b in bins]); acc["b"].append([Lb.ravel()[b].mean() for b in bins])
        acc["ea"].append([ea.ravel()[b].mean() for b in bins]); acc["eb"].append([eb.ravel()[b].mean() for b in bins])
        ea0, eb0 = ea - ea.mean(), eb - eb.mean()
        acc["enA"].append([(ea0.ravel()[b] ** 2).sum() for b in bins]); acc["enB"].append([(eb0.ravel()[b] ** 2).sum() for b in bins])
        per.append((os.path.basename(l), (ea0 ** 2).mean(), (eb0 ** 2).mean(), ea.mean(), eb.mean()))
    m = {k: np.mean(v, axis=0) for k, v in acc.items()}
    print(f"sigma {SIGMA} px low-pass of the luma; 8 equal bins by the INPUT's regional brightness (1 = darkest region ... 8 = brightest); mean over {len(fl)} images" + ("; outputs scaled to the reference's mean luma" if a.matched else ""))
    print(f"{'bin':>3s} {'input':>7s} {'reference':>10s} {a.name_a:>9s} {a.name_b:>9s} | {'signed err ' + a.name_a:>16s} {'signed err ' + a.name_b:>16s} | {'share of err energy ' + a.name_a:>26s} {a.name_b:>8s}")
    sa, sb = m["enA"] / max(m["enA"].sum(), 1e-12) * 100, m["enB"] / max(m["enB"].sum(), 1e-12) * 100
    for i in range(NB):
        print(f"{i + 1:3d} {m['in'][i]:7.3f} {m['ref'][i]:10.3f} {m['a'][i]:9.3f} {m['b'][i]:9.3f} | {m['ea'][i]:+16.3f} {m['eb'][i]:+16.3f} | {sa[i]:25.1f}% {sb[i]:7.1f}%")
    print(f"\nper image: low-pass error energy (per-image mean removed) and the mean error (brightness offset), {a.name_a} | {a.name_b}")
    for n, ea_, eb_, oa, ob in per:
        print(f"  {n:10s} {ea_:9.5f} | {eb_:9.5f}   ratio {eb_ / max(ea_, 1e-12):5.2f}    offset {oa:+.3f} | {ob:+.3f}")
    ra, rb = np.mean([q[1] for q in per]), np.mean([q[2] for q in per])
    print(f"mean low-pass error energy: {a.name_a} {ra:.5f}  {a.name_b} {rb:.5f}   ratio {rb / max(ra, 1e-12):.2f}")
    gap = [q[2] - q[1] for q in per]
    top = np.argsort(gap)[::-1][:5]
    print("the 5 images with the largest gap (ours - S2UNet) hold " + f"{100 * sum(gap[i] for i in top) / sum(gap):.0f}% of the total gap: " + ", ".join(per[i][0] for i in top))


if __name__ == "__main__":
    main()
