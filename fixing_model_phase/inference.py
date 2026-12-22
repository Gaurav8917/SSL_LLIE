"""Enhance any folder of images with a trained checkpoint (any dataset, any image size, no reference needed).

  python -m fixing_model_phase.inference --checkpoint <weights.pth> --low_dir <images> --save_dir <output> [--high_dir <references>]

* The network runs on the NATIVE image (no resize). The output is R with the exposure-hold step, saved as 8-bit PNG
  exactly like the authors' test.py (multiply by 255, truncate).
* With --high_dir (paired datasets such as LOL, LOL-v2, LSRW) PSNR / SSIM are printed in the authors' protocol
  (RGB, data_range 1.0, files paired by sorted order). Without it (unpaired sets) only the images are written.
* Settings come from config.json next to the checkpoint; if it is missing, the default Config is used."""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from .config import Config
from .data import list_names, load_image
from .model import Phase6Net
from .monitor import score, to_uint8


def load_model(checkpoint: str, device):
    """Model with the weights of `checkpoint` (a file with a "model" state dict)."""
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "config.json")
    cfg = Config(**json.load(open(cfg_path))["phase6"]) if os.path.exists(cfg_path) else Config()
    model = Phase6Net(cfg).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    return model.eval()


@torch.no_grad()
def enhance_folder(model, low_dir, save_dir, high_dir=None, device="cpu", verbose=True):
    """Enhance every image of low_dir, write PNGs to save_dir, return (mean PSNR, mean SSIM) if high_dir is given."""
    os.makedirs(save_dir, exist_ok=True)
    lows = list_names(low_dir)
    highs = list_names(high_dir) if high_dir else None
    if highs is not None:
        if len(highs) != len(lows):
            raise RuntimeError(f"{len(lows)} low images but {len(highs)} reference images")
        if lows != highs:
            print("WARNING: file names differ between the folders; pairing by sorted order (as the authors' evaluate.py does)")
    ps, ss = [], []
    for i, n in enumerate(lows):
        x = load_image(os.path.join(low_dir, n)).unsqueeze(0).to(device)
        u8 = to_uint8(model.enhance(x))
        Image.fromarray(u8).save(os.path.join(save_dir, os.path.splitext(n)[0] + ".png"))
        if highs is not None:
            g = load_image(os.path.join(high_dir, highs[i])).unsqueeze(0).to(device)
            p, s = score(u8, g, device)
            ps.append(p)
            ss.append(s)
            if verbose:
                print(f"  {n:16s} PSNR {p:.3f}  SSIM {s:.4f}")
    print(f"wrote {len(lows)} images to {save_dir}")
    if highs is not None:
        print(f"AUTHORS' PROTOCOL (native, RGB, data_range 1.0, 8-bit files), {len(ps)} images:  PSNR {np.mean(ps):.4f}  SSIM {np.mean(ss):.4f}")
        return float(np.mean(ps)), float(np.mean(ss))


def main():
    p = argparse.ArgumentParser(description="Enhance a folder of images with a trained checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--high_dir", default=None, help="optional references: prints PSNR / SSIM")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    enhance_folder(load_model(a.checkpoint, device), a.low_dir, a.save_dir, a.high_dir, device, not a.quiet)


if __name__ == "__main__":
    main()
