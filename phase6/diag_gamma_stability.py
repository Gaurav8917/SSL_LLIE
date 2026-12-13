"""Measurement only, REFERENCE-FREE (no ground truth is read): does a model keep the same REGIONAL TONE when the input is darkened by a gamma?
Step 1  make the exposure-changed inputs (8-bit PNG, same file names), I' = I ** gamma:  python -m phase6.diag_gamma_stability make --low_dir .../eval15/low --out_dir <gamma dir> [--gamma 1.25]
        (default 1.25 DARKENS a [0,1] image; 0.8 would brighten it. The idea of a gamma-changed second view is S2UNet's: credit it in the paper)
Step 2  run each model on both folders (ours: eval_official --checkpoint ... --out_exposure hold --low_dir <dir> --save_dir <out>; S2UNet: the authors' test.py as for official_out).
Step 3  compare:  python -m phase6.diag_gamma_stability compare --a1 <S2UNet out on I> --a2 <S2UNet out on I'> --b1 <our out on I> --b2 <our out on I'>
Per image, per model: the two outputs' luma (BT.601) and max-RGB are low-passed (Gaussian sigma 16 px), the per-image MEAN is removed (a global brightness change is allowed), and the mean-square difference between the
two outputs is reported, also divided by the variance of the regional tone of the output on I (so images with little regional contrast count fairly)."""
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


def make(a):
    os.makedirs(a.out_dir, exist_ok=True)
    for f in _files(a.low_dir):
        x = np.clip(rgb(f), 0, 1) ** a.gamma
        Image.fromarray(np.round(x * 255.0).astype("uint8")).save(os.path.join(a.out_dir, os.path.splitext(os.path.basename(f))[0] + ".png"))
    print(f"wrote {len(_files(a.out_dir))} images (I ** {a.gamma}) to {a.out_dir}")


def tone(x, kind):
    q = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]) if kind == "luma" else x.max(2)
    return gaussian_filter(q, SIGMA, mode="reflect")


def stab(p1, p2):
    x1, x2 = rgb(p1), rgb(p2)
    out = []
    for kind in ("luma", "max"):
        t1, t2 = tone(x1, kind), tone(x2, kind)
        d = (t2 - t2.mean()) - (t1 - t1.mean())
        out.append((np.mean(d ** 2), np.var(t1), t2.mean() - t1.mean()))
    return out


def compare(a):
    f1, f2, g1, g2 = _files(a.a1), _files(a.a2), _files(a.b1), _files(a.b2)
    assert len(f1) == len(f2) == len(g1) == len(g2), "folder sizes differ"
    rows = []
    for p, q, r, s in zip(f1, f2, g1, g2):
        rows.append((os.path.basename(p), stab(p, q), stab(r, s)))
    print(f"regional-tone change between the outputs on I and on the gamma-changed I (sigma {SIGMA}, per-image mean removed); reference NOT used")
    print(f"{'image':10s} | luma diff-energy {a.name_a:>7s} {a.name_b:>8s} ratio | relative to tone variance {a.name_a:>7s} {a.name_b:>8s} | max-RGB diff-energy {a.name_a:>7s} {a.name_b:>8s} | mean luma shift {a.name_a:>7s} {a.name_b:>7s}")
    for n, sa, sb in rows:
        print(f"{n:10s} | {'':17s} {sa[0][0]:7.5f} {sb[0][0]:8.5f} {sb[0][0] / max(sa[0][0], 1e-12):5.2f} | {'':25s} {sa[0][0] / max(sa[0][1], 1e-12):7.3f} {sb[0][0] / max(sb[0][1], 1e-12):8.3f} | {'':20s} {sa[1][0]:7.5f} {sb[1][0]:8.5f} | {'':15s} {sa[0][2]:+7.3f} {sb[0][2]:+7.3f}")
    ma, mb = np.mean([r[1][0][0] for r in rows]), np.mean([r[2][0][0] for r in rows])
    ra, rb = np.mean([r[1][0][0] / max(r[1][0][1], 1e-12) for r in rows]), np.mean([r[2][0][0] / max(r[2][0][1], 1e-12) for r in rows])
    xa, xb = np.mean([r[1][1][0] for r in rows]), np.mean([r[2][1][0] for r in rows])
    print(f"MEAN luma diff-energy {a.name_a} {ma:.5f}  {a.name_b} {mb:.5f}  ratio {mb / max(ma, 1e-12):.2f};  relative {ra:.3f} | {rb:.3f};  max-RGB diff-energy {xa:.5f} | {xb:.5f}")
    print("RULE (set before the result): ours >= 1.5 x S2UNet on the mean luma diff-energy -> H4 supported (ours is less stable); <= 1.0 -> H4 not supported.")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--low_dir", required=True)
    m.add_argument("--out_dir", required=True)
    m.add_argument("--gamma", type=float, default=1.25)
    c = sub.add_parser("compare")
    for k in ("a1", "a2", "b1", "b2"):
        c.add_argument(f"--{k}", required=True)
    c.add_argument("--name_a", default="S2UNet")
    c.add_argument("--name_b", default="ours")
    a = p.parse_args()
    make(a) if a.cmd == "make" else compare(a)


if __name__ == "__main__":
    main()
