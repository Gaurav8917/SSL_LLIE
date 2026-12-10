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


def _ramp_window(length: int, overlap: int, at_start: bool, at_end: bool) -> torch.Tensor:
    """1-D blending weights: 1 inside, a linear ramp over `overlap` pixels at an inner tile edge."""
    w = torch.ones(length)
    if overlap > 0:
        ramp = torch.linspace(0.0, 1.0, overlap + 2)[1:-1]
        if not at_start:
            w[:overlap] = ramp
        if not at_end:
            w[-overlap:] = ramp.flip(0)
    return w


def _starts(total: int, tile: int, stride: int):
    if total <= tile:
        return [0]
    starts = list(range(0, total - tile + 1, stride))
    if starts[-1] + tile < total:
        starts.append(total - tile)
    return starts


def run_model(model, image, tile: int, overlap: int, keys):
    """Run the model on (1,3,H,W).  With tile > 0 and a larger image, process overlapping tiles
    and blend them with linear ramps.  Returns {key: (C,H,W) CPU tensor}.

    Tiles are processed independently, so attention statistics (channel attention pools over the
    whole input) are computed per tile and the result can differ slightly from a full-image run.
    """
    _, _, h, w = image.shape
    if tile <= 0 or (h <= tile and w <= tile):
        out = model(image, inject_noise=False)
        return {k: out[k][0].float().cpu() for k in keys}
    if overlap * 2 >= tile:
        raise ValueError(f"--overlap ({overlap}) must be smaller than half of --tile ({tile})")
    stride = tile - overlap
    acc, wsum = {}, torch.zeros(1, h, w)
    for y in _starts(h, tile, stride):
        for x in _starts(w, tile, stride):
            th, tw = min(tile, h - y), min(tile, w - x)
            patch = image[:, :, y:y + th, x:x + tw]
            out = model(patch, inject_noise=False)
            win = (_ramp_window(th, overlap, y == 0, y + th >= h)[:, None]
                   * _ramp_window(tw, overlap, x == 0, x + tw >= w)[None, :]).unsqueeze(0)
            for k in keys:
                pred = out[k][0].float().cpu()
                if k not in acc:
                    acc[k] = torch.zeros(pred.shape[0], h, w)
                acc[k][:, y:y + th, x:x + tw] += pred * win
            wsum[:, y:y + th, x:x + tw] += win
            del out, patch
            if image.is_cuda:
                torch.cuda.empty_cache()
    return {k: v / wsum.clamp(min=1e-8) for k, v in acc.items()}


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
    p.add_argument("--tile", type=int, default=0,
                   help="process large images in tiles of TILE x TILE pixels (0 = whole image). "
                        "Use e.g. 2048 or 1024 if you get an out-of-memory error. The result can "
                        "differ from a whole-image run (about 2%% of the intensity range on average in "
                        "one test), so do not use tiled outputs for metrics")
    p.add_argument("--overlap", type=int, default=64, help="overlap between tiles, in pixels")
    p.add_argument("--save_components", action="store_true",
                   help="also write the illumination maps L_l and L_n")
    # Architecture switches of the ablation (must match how the checkpoint was trained).
    p.add_argument("--curve_iters", type=int, default=0, help="A5 checkpoint: same value as in training")
    p.add_argument("--global_lprox", action="store_true", help="A5 checkpoint")
    p.add_argument("--gain_cond", action="store_true", help="A4 checkpoint")
    p.add_argument("--priors", action="store_true", help="A6 checkpoint")
    p.add_argument("--analytic_L", default="", choices=["", "maxrgb", "envelope"], help="A7 checkpoint")
    p.add_argument("--wavelet_level", type=int, default=3, help="A7 envelope checkpoint: same value as in training")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    cfg.model.curve_iters = args.curve_iters
    cfg.model.use_global_lprox = args.global_lprox
    cfg.model.use_gain_cond = args.gain_cond
    cfg.model.use_priors = args.priors
    cfg.model.analytic_L = args.analytic_L
    cfg.model.wavelet_level = args.wavelet_level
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

        keys = ["enhanced"] + (["illum_low", "illum_aux"] if args.save_components else [])
        with torch.no_grad():
            out = run_model(model, image, args.tile, args.overlap, keys)

        # Sec. III-C: the refined reflectance R is the enhanced result.
        save_image(torch.clamp(out["enhanced"], 0, 1),
                   os.path.join(args.output, name))

        if args.save_components:
            stem = os.path.splitext(name)[0]
            for key, suffix in (("illum_low", "_L_l"), ("illum_aux", "_L_n")):
                comp = torch.clamp(out[key], 0, 1).repeat(3, 1, 1)
                save_image(comp, os.path.join(args.output,
                                              f"{stem}{suffix}.png"))
        print(f"{name} -> {os.path.join(args.output, name)}")


if __name__ == "__main__":
    main()
