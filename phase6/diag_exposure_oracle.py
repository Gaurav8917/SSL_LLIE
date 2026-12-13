"""ORACLE DIAGNOSTIC (uses the reference; an upper-bound test, NOT a method; nothing is chosen from it for the model):
how much could the score gain if the mean brightness of every output image were exactly the reference's?
Per image: x' = clamp(x * (mean luma of reference / mean luma of x), 0, 1)   (BT.601 luma; one gain per image, nothing else changes).
Written as 8-bit files (rounded; the inputs are already 8-bit) and scored in the authors' protocol (native, torchmetrics data_range 1.0).
Several folders can be given (for example ours and S2UNet), each is scored unchanged and after the oracle.
  python -m phase6.diag_exposure_oracle --dirs /kaggle/working/ours_out_s42 /kaggle/working/official_out --high_dir .../eval15/high"""
import argparse
import os
import tempfile

import numpy as np
from PIL import Image

from .eval_official import _files, score_folder


def _load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def luma(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", nargs="+", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--save_root", default=None)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    root = a.save_root or tempfile.mkdtemp(prefix="p6_expo_oracle_")
    fh = _files(a.high_dir)
    for d in a.dirs:
        fa = _files(d)
        assert len(fa) == len(fh), "folder sizes differ"
        out = os.path.join(root, os.path.basename(os.path.normpath(d)) + "_oracle")
        os.makedirs(out, exist_ok=True)
        print(f"\n===== {d} =====")
        print(f"{'image':10s} {'mean luma':>9s} {'reference':>10s} {'gain':>6s}")
        gains = []
        for fo, fr in zip(fa, fh):
            x, r = _load(fo), _load(fr)
            g = luma(r).mean() / max(luma(x).mean(), 1e-6)
            gains.append(g)
            Image.fromarray(np.clip(np.round(np.clip(x * g, 0, 1) * 255.0), 0, 255).astype("uint8")).save(os.path.join(out, os.path.basename(fo)))
            print(f"{os.path.basename(fo):10s} {luma(x).mean():9.3f} {luma(r).mean():10.3f} {g:6.3f}")
        print(f"mean gain {np.mean(gains):.3f}   mean |gain-1| {np.mean(np.abs(np.array(gains) - 1)):.3f}")
        print("--- unchanged ---")
        score_folder(d, a.high_dir, a.device, verbose=False)
        print("--- ORACLE: mean brightness set to the reference's (upper-bound test, not a method) ---")
        score_folder(out, a.high_dir, a.device, verbose=False)
    print(f"\noracle images written under {root}")


if __name__ == "__main__":
    main()
