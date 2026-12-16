"""No training, no reference: shows every image of the START pipeline (steps 1-7) for chosen low-light images, at native size, and prints the numbers.
  python -m phase6.show_start_steps --low_dir .../eval15/low --names 778.png 1.png --out_dir /kaggle/working/start_steps [--all]
Panel (2 rows x 4): input I | L0 = max-RGB | L_s = bilateral(L0) | F = target
                    R0 = I / L0 | R_start = clamp(R0*F) | L_start = clamp(L0/F) | |R_start*L_start - I| x 10 (should be black)
One PNG per image is written to --out_dir (and its path printed)."""
import argparse
import os

import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Phase6Config
from .prep import build_start

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True)
    p.add_argument("--names", nargs="*", default=["778.png"])
    p.add_argument("--all", action="store_true", help="every image of the folder")
    p.add_argument("--target", default="arctan")
    p.add_argument("--out_dir", default="start_steps")
    a = p.parse_args()
    cfg = Phase6Config(target=a.target)
    names = sorted(f for f in os.listdir(a.low_dir) if f.lower().endswith(EXT)) if a.all else a.names
    os.makedirs(a.out_dir, exist_ok=True)
    for n in names:
        x = torch.from_numpy(np.asarray(Image.open(os.path.join(a.low_dir, n)).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            st = build_start(x, cfg)
        diff = (st["R_start"] * st["L_start"] - x).abs() * 10.0
        r0max = st["R0"].amax(dim=1)
        print(f"{n}: size {x.shape[-1]}x{x.shape[-2]} | mean L0 {st['L0'].mean():.4f} | sigma_hat {float(st['sigma'][0]):.5f} | sigma_r {float(st['sigma_r'][0]):.5f} | "
              f"psi {float(st['psi'][0]):.2f} | mean F {st['F'].mean():.4f} | min of max-channel of R0 {float(r0max.min()):.4f} (1 = colour only) | "
              f"mean R_start {st['R_start'].mean():.4f} | start exact fraction {float(st['start_exact_fraction']):.4f} | max |R_start*L_start - I| {float((st['R_start'] * st['L_start'] - x).abs().max()):.4f}")
        panels = [("input I", x[0]), ("L0 = max-RGB", st["L0"][0]), ("L_s = bilateral(L0)", st["L_s"][0]), ("F = target", st["F"][0]),
                  ("R0 = I / L0", st["R0"][0]), ("R_start = clamp(R0*F)", st["R_start"][0]), ("L_start = clamp(L0/F)", st["L_start"][0]), ("|R_start*L_start - I| x10", diff[0])]
        fig, ax = plt.subplots(2, 4, figsize=(20, 7.5))
        for k, (t, im) in enumerate(panels):
            axk = ax[k // 4, k % 4]
            im = im.clamp(0, 1).cpu().numpy()
            if im.shape[0] == 1:
                axk.imshow(im[0], cmap="gray", vmin=0, vmax=1)
            else:
                axk.imshow(im.transpose(1, 2, 0))
            axk.set_title(t); axk.axis("off")
        plt.tight_layout()
        out = os.path.join(a.out_dir, os.path.splitext(n)[0] + "_start_steps.png")
        plt.savefig(out, dpi=60); plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
