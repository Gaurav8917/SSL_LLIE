"""ORACLE DIAGNOSTIC (uses the reference; it is an upper-bound test, NOT a method and nothing is chosen from it for the model):
how much could the score gain if the colour saturation of our output were as strong as the reference's?
Per image: a chroma gain g is found (bisection) so that  x' = clamp(Y + g * (x - Y), 0, 1)  has the same mean HSV saturation as the reference
(same definition as diag_contrast_sat; Y = BT.601 luma of x, so the luma is kept before the clamp). The new images are written as 8-bit files
(rounded; the input files are already 8-bit) and scored in the authors' protocol (native, torchmetrics data_range 1.0).
  python -m phase6.diag_sat_oracle --dir_a <our saved output> --high_dir .../eval15/high [--save_dir /kaggle/working/oracle_sat]"""
import argparse
import os
import tempfile

import numpy as np
from PIL import Image

from .diag_contrast_sat import stats
from .eval_official import _files, score_folder


def _load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def apply_gain(x, g):
    Y = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
    return np.clip(Y + g * (x - Y), 0.0, 1.0)


def find_gain(x, target, lo=0.2, hi=4.0, it=30):
    f = lambda g: stats(apply_gain(x, g))[0]
    if f(hi) < target:
        return hi
    if f(lo) > target:
        return lo
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir_a", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--save_dir", default=None)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    out = a.save_dir or tempfile.mkdtemp(prefix="p6_oracle_")
    os.makedirs(out, exist_ok=True)
    fa, fh = _files(a.dir_a), _files(a.high_dir)
    assert len(fa) == len(fh), "folder sizes differ"
    print("ORACLE (uses the reference): per-image chroma gain g so that the mean saturation equals the reference's")
    print(f"{'image':10s} {'sat ours':>9s} {'sat ref':>8s} {'g':>6s} {'sat after':>10s}")
    gs = []
    for fo, fr in zip(fa, fh):
        x, r = _load(fo), _load(fr)
        t = stats(r)[0]
        g = find_gain(x, t)
        y = apply_gain(x, g)
        gs.append(g)
        Image.fromarray(np.clip(np.round(y * 255.0), 0, 255).astype("uint8")).save(os.path.join(out, os.path.basename(fo)))
        print(f"{os.path.basename(fo):10s} {stats(x)[0]:9.3f} {t:8.3f} {g:6.2f} {stats(y)[0]:10.3f}")
    print(f"mean gain {np.mean(gs):.2f}")
    print("\n--- our saved output, unchanged ---")
    score_folder(a.dir_a, a.high_dir, a.device, verbose=False)
    print("--- ORACLE: saturation matched to the reference (upper-bound test, not a method) ---")
    score_folder(out, a.high_dir, a.device, verbose=False)
    print(f"oracle images written to {out}")


if __name__ == "__main__":
    main()
