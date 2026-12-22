"""Run a trained checkpoint on ANY folder of images (any dataset, any size) and save the enhanced images.
The image goes through the network at its native resolution; the output is R with the exposure-hold step, written as 8-bit files
exactly like the authors' test.py. If --high_dir is given, PSNR / SSIM against the references are also printed (uses the reference, scoring only).

  python -m fixing_model_phase.inference --checkpoint fixing_model_phase/weights/best_eval15.pth --input_dir <low images> --output_dir <out> [--high_dir <references>]
"""
import argparse
import json
import os

import numpy as np
import torch

from .config import Config
from .data import list_names, load_image
from .model import Phase6Net
from .monitor import score, to_uint8


def load_model(checkpoint: str, device) -> Phase6Net:
    """Build the model from config.json next to the checkpoint (if present) and load the weights."""
    cfg = Config()
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "config.json")
    if os.path.exists(cfg_path):
        cfg = Config(**json.load(open(cfg_path))["phase6"])
    model = Phase6Net(cfg).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])   # weights only: no code is executed
    return model.eval()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description="Enhance a folder of low-light images with a trained checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--high_dir", default=None, help="optional references (same file names): prints PSNR / SSIM, scoring only")
    p.add_argument("--keep_format", action="store_true",
                   help="save each output under the input's own file name (same extension, PIL default settings), exactly like the authors' S2UNet test.py: "
                        "a .jpg input gives a JPEG output (quality 75), .bmp gives BMP, .png gives PNG. Default: always lossless PNG")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    model = load_model(a.checkpoint, device)
    os.makedirs(a.output_dir, exist_ok=True)
    from PIL import Image
    ps, ss = [], []
    names = list_names(a.input_dir)
    refs = dict(zip(names, names))                                   # reference file name of each input (same name by default)
    if a.high_dir:
        high_names = list_names(a.high_dir)
        if len(high_names) != len(names):
            raise RuntimeError(f"{len(names)} input images but {len(high_names)} reference images")
        if any(n not in set(high_names) for n in names):             # names differ (e.g. low00690.png / normal00690.png): pair by sorted order
            refs = dict(zip(names, high_names))
            print("File names differ, so images are paired by sorted order (as the authors' evaluate.py does). First pairs:")
            for n in names[:3]:
                print(f"  {n}  <->  {refs[n]}")
    for n in names:
        x = load_image(os.path.join(a.input_dir, n)).unsqueeze(0).to(device)
        u8 = to_uint8(model.enhance(x))
        Image.fromarray(u8).save(os.path.join(a.output_dir, n if a.keep_format else os.path.splitext(n)[0] + ".png"))
        if a.high_dir:
            g = load_image(os.path.join(a.high_dir, refs[n])).unsqueeze(0).to(device)
            p_, s_ = score(u8, g, device)
            ps.append(p_)
            ss.append(s_)
    print(f"{len(names)} images enhanced -> {a.output_dir}")
    if ps:
        print(f"AUTHORS' PROTOCOL (native, RGB, torchmetrics data_range 1.0, 8-bit files), {len(ps)} images:  PSNR {np.mean(ps):.4f}  SSIM {np.mean(ss):.4f}")


if __name__ == "__main__":
    main()
