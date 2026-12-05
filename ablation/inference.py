"""
Enhance a single image or a folder of images with a trained S2UNet.

Example
-------
python inference.py --checkpoint runs/s2unet/best.pth ^
    --input data/LIME --output results/LIME
"""

import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageOps

from config import get_config
from s2unet.dataset import IMAGE_EXTENSIONS
from s2unet.model import S2UNet
from s2unet.utils import load_checkpoint, save_image, set_seed

try:  # optional AVIF support for Pillow versions that need the plugin
    import pillow_avif  # noqa: F401
except ImportError:
    pass

# Inference accepts more formats than training does.  WebP is read by the standard Pillow;
# AVIF needs Pillow >= 11.3 or `pip install pillow-avif-plugin`.
INPUT_EXTENSIONS = tuple(IMAGE_EXTENSIONS) + (".webp", ".avif")
# These are written back as PNG (lossless; WebP/AVIF output would need more codecs).
WRITE_AS_PNG = (".webp", ".avif")


def load_any(path: str, size=None) -> torch.Tensor:
    """Read an image as a float tensor (3, H, W) in [0, 1], applying the EXIF orientation."""
    try:
        image = Image.open(path)
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception as err:
        if path.lower().endswith(".avif"):
            raise RuntimeError(
                f"Cannot read {path}: this Pillow cannot open AVIF. Upgrade Pillow (>= 11.3) "
                f"or run `pip install pillow-avif-plugin`. ({err})")
        raise
    if size is not None:
        image = image.resize((size, size), Image.BICUBIC)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def collect_inputs(path: str):
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        names = sorted(f for f in os.listdir(path)
                       if f.lower().endswith(INPUT_EXTENSIONS))
        if not names:
            raise FileNotFoundError(f"No images in {path}")
        return [os.path.join(path, n) for n in names]
    raise FileNotFoundError(path)


def parse_args():
    p = argparse.ArgumentParser(description="Run S2UNet on images")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--output", default="results")
    p.add_argument("--size", type=int, default=0,
                   help="resize to SIZE x SIZE; 0 keeps the native resolution")
    p.add_argument("--save_components", action="store_true",
                   help="also write the illumination maps L_l and L_n")
    # Architecture switches of the ablation (must match how the checkpoint was trained).
    p.add_argument("--curve_iters", type=int, default=0, help="A5 checkpoint: same value as in training")
    p.add_argument("--global_lprox", action="store_true", help="A5 checkpoint")
    p.add_argument("--gain_cond", action="store_true", help="A4 checkpoint")
    p.add_argument("--priors", action="store_true", help="A6 checkpoint")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    cfg.model.curve_iters = args.curve_iters
    cfg.model.use_global_lprox = args.global_lprox
    cfg.model.use_gain_cond = args.gain_cond
    cfg.model.use_priors = args.priors
    set_seed(cfg.train.seed)
    device = torch.device(args.device)
    size = args.size if args.size and args.size > 0 else None

    model = S2UNet(cfg).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    paths = collect_inputs(args.input)
    os.makedirs(args.output, exist_ok=True)

    for path in paths:
        name = os.path.basename(path)
        if name.lower().endswith(WRITE_AS_PNG):
            name = os.path.splitext(name)[0] + ".png"
        image = load_any(path, size).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(image, inject_noise=False)

        # Sec. III-C: the refined reflectance R is the enhanced result.
        save_image(torch.clamp(out["enhanced"][0], 0, 1),
                   os.path.join(args.output, name))

        if args.save_components:
            stem = os.path.splitext(name)[0]
            for key, suffix in (("illum_low", "_L_l"), ("illum_aux", "_L_n")):
                comp = torch.clamp(out[key][0], 0, 1).repeat(3, 1, 1)
                save_image(comp, os.path.join(args.output,
                                              f"{stem}{suffix}.png"))
        print(f"{name} -> {os.path.join(args.output, name)}")


if __name__ == "__main__":
    main()
