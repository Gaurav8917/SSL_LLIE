"""Measurement only (uses the reference only for display): where in the scene does the LARGE-SCALE luma error sit?
Per chosen image one row: input (shown with gamma 0.45 so the dark image is visible), reference, S2UNet, ours, then the SIGNED low-pass (Gaussian sigma 16 px) luma error
(output - reference, per-image mean removed) of S2UNet and of ours, on the same colour scale (red = output too bright there, blue = too dark).
  python -m phase6.diag_panel_tone --low_dir .../eval15/low --high_dir .../eval15/high --dir_a <S2UNet out> --dir_b <our out> --names 1.png 547.png 111.png 55.png 23.png [--matched] --out panel.png"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIGMA = 16


def rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def luma(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--dir_a", required=True)
    p.add_argument("--dir_b", required=True)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--matched", action="store_true")
    p.add_argument("--vmax", type=float, default=0.25)
    p.add_argument("--out", default="panel_tone.png")
    a = p.parse_args()
    n = len(a.names)
    fig, ax = plt.subplots(n, 6, figsize=(24, 2.6 * n), squeeze=False)
    titles = ["input (gamma 0.45)", "reference", "S2UNet", "ours", "S2UNet low-pass error", "ours low-pass error"]
    for r, name in enumerate(a.names):
        Xi, Xr = rgb(os.path.join(a.low_dir, name)), rgb(os.path.join(a.high_dir, name))
        Xa, Xb = rgb(os.path.join(a.dir_a, name)), rgb(os.path.join(a.dir_b, name))
        if a.matched:
            m = luma(Xr).mean()
            Xa, Xb = np.clip(Xa * m / max(luma(Xa).mean(), 1e-6), 0, 1), np.clip(Xb * m / max(luma(Xb).mean(), 1e-6), 0, 1)
        Lr = gaussian_filter(luma(Xr), SIGMA, mode="reflect")
        ea, eb = gaussian_filter(luma(Xa), SIGMA, mode="reflect") - Lr, gaussian_filter(luma(Xb), SIGMA, mode="reflect") - Lr
        ea, eb = ea - ea.mean(), eb - eb.mean()
        for c, im in enumerate([np.clip(Xi, 0, 1) ** 0.45, Xr, Xa, Xb]):
            ax[r, c].imshow(im)
        ax[r, 4].imshow(ea, cmap="bwr", vmin=-a.vmax, vmax=a.vmax)
        ax[r, 5].imshow(eb, cmap="bwr", vmin=-a.vmax, vmax=a.vmax)
        ax[r, 0].set_ylabel(name)
        ax[r, 4].set_xlabel(f"energy {np.mean(ea ** 2):.5f}")
        ax[r, 5].set_xlabel(f"energy {np.mean(eb ** 2):.5f}")
        for c in range(6):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(titles[c])
    plt.tight_layout()
    plt.savefig(a.out, dpi=70)
    print("saved", a.out)


if __name__ == "__main__":
    main()
