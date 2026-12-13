"""Measurement only, reference-free (no high-quality images are read): does adding the Loss-7 noise change the START state systematically?
For every image of --low_dir (first --count images), the noisy copy I' is made exactly as in training (add_consist_noise at the image's own sigma_hat),
and the start states of I and I' are compared (per image, then the mean over images and over the darkest third of the pixels by L0 of the clean image):
  mean I, mean I'            (clipping at 0 raises the mean of dark pixels)
  mean L0 (max-RGB), L0'     (the max over three noisy channels is biased upwards)
  mean F, F'                 (the anchor target of the clean / noisy input)
  mean luma of R_start, R_start'
A ratio above 1 means the noisy start is brighter than the clean one, so 'R(I') must equal R(I)' fights the anchor max_c R ~ F.
  python -m phase6.diag_consist_bias --checkpoint <run>/last.pth --low_dir .../our485/low [--count 32]"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from . import _BASE  # noqa: F401
from .config import Phase6Config
from .model import luma_bt601
from .prep import add_consist_noise, build_start

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="only its config.json is read")
    p.add_argument("--low_dir", required=True)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args()
    cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase6"])
    files = sorted(f for f in os.listdir(a.low_dir) if f.lower().endswith(EXT))[: a.count]
    for mode in ("signal", "gauss"):
        g = torch.Generator().manual_seed(0)
        rows = []
        for f in files:
            im = Image.open(os.path.join(a.low_dir, f)).convert("RGB").resize((a.size, a.size), Image.BILINEAR)
            x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            st = build_start(x, cfg)
            xn = add_consist_noise(x, st["sigma"], mode, g)
            sn = build_start(xn, cfg)
            dark = st["L0"] <= torch.quantile(st["L0"].flatten(), 1 / 3)
            m = lambda t, mask=None: (t[mask] if mask is not None else t).mean().item()
            rows.append([m(x), m(xn), m(st["L0"]), m(sn["L0"]), m(st["F"]), m(sn["F"]),
                         m(luma_bt601(st["R_start"].clamp(0, 1))), m(luma_bt601(sn["R_start"].clamp(0, 1))),
                         m(luma_bt601(st["R_start"].clamp(0, 1)), dark), m(luma_bt601(sn["R_start"].clamp(0, 1)), dark), st["sigma"].item()])
        r = np.array(rows)
        print(f"\n=== noise mode '{mode}' ({len(files)} images of {a.low_dir}, resized {a.size}) ===")
        print(f"mean sigma_hat {r[:, 10].mean():.4f}")
        for name, i, j in (("image mean", 0, 1), ("L0 (max-RGB)", 2, 3), ("F (anchor target)", 4, 5),
                           ("luma of R_start", 6, 7), ("luma of R_start, darkest third of pixels", 8, 9)):
            print(f"  {name:42s} clean {r[:, i].mean():.4f}  noisy {r[:, j].mean():.4f}  ratio noisy/clean {r[:, j].mean() / r[:, i].mean():.3f}   images where noisy is brighter: {(r[:, j] > r[:, i]).sum()}/{len(r)}")


if __name__ == "__main__":
    main()
