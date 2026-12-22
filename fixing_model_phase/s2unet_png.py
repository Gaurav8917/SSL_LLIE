"""Run the AUTHORS' released S2UNet weights on a folder of images and save the enhanced images as lossless PNG.
Why: the authors' test.py saves each output in the input's own format, so .jpg inputs come back JPEG-compressed, which changes NIQE / BRISQUE.
Our own inference.py writes PNG, so for a fair comparison both models must be saved the same way.
This script uses the authors' network code and weights from a clone of https://github.com/J-Liu-DL/S2UNet (nothing is copied here) and does exactly what
their test.py does (native size, R clamped to [0,1], x255 and truncated to 8 bit); only the file format differs. The weights are loaded weights-only.

  python -m fixing_model_phase.s2unet_png --s2unet_dir <clone of the authors' repo> --input_dir <low-light images> --output_dir <out>"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

from .data import list_names


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description="Authors' S2UNet weights -> lossless PNG outputs")
    p.add_argument("--s2unet_dir", required=True, help="clone of the authors' repo (it holds network/ and checkpoints/new_model_weights.pth)")
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--weights", default=None, help="default: <s2unet_dir>/checkpoints/new_model_weights.pth")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    sys.path.insert(0, os.path.abspath(a.s2unet_dir))
    from network.total_module import RetinexUnfoldingNetUnsupervised_Test        # the authors' network
    device = torch.device(a.device)
    ckpt = torch.load(a.weights or os.path.join(a.s2unet_dir, "checkpoints", "new_model_weights.pth"), map_location=device, weights_only=True)
    model = RetinexUnfoldingNetUnsupervised_Test(num_steps=ckpt.get("num_steps", 3)).to(device)     # same as their test.py
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()
    os.makedirs(a.output_dir, exist_ok=True)
    names = list_names(a.input_dir)
    for n in names:
        x = torch.from_numpy(np.asarray(Image.open(os.path.join(a.input_dir, n)).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        R, _, _ = model(x)
        u8 = (R.squeeze(0).cpu().clamp(0, 1).numpy() * 255.0).clip(0, 255).astype("uint8").transpose(1, 2, 0)
        Image.fromarray(u8).save(os.path.join(a.output_dir, os.path.splitext(n)[0] + ".png"))
    print(f"{len(names)} images enhanced with the authors' S2UNet weights -> {a.output_dir} (PNG)")


if __name__ == "__main__":
    main()
