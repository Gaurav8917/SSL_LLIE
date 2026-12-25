"""Enhance any folder with the fixing_model_phase weights, choosing the cleaning step and the brightness target.

  python -m rdm_phase.inference --clean rdm --rdm_dir <train_rdm out_dir> --input_dir <low images> --output_dir <out> [--high_dir <refs>]

  --clean none | wavelet | rdm        --target stable | old
  baseline = --clean none    --target old
  new      = --clean wavelet --target stable
  RDM      = --clean rdm     --target stable   (default)"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from fixing_model_phase.inference import load_model as load_old
from run1_phase.clean import clean_input
from run1_phase.config import Config
from run1_phase.data import list_names, load_image
from run1_phase.inference import load_model as load_stable
from run1_phase.model import exposure_hold
from run1_phase.monitor import score, to_uint8

from .rdm import RDM

WAVELET_C = 1.2436857819557265      # c of the wavelet-cleaned training images (the "new" version)
DEFAULT_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixing_model_phase", "weights", "last.pth")


def build(clean: str, target: str, checkpoint: str, rdm_dir: str, device):
    """Returns enhance(I) -> (final image, image after the cleaning step)."""
    rdm, c = None, WAVELET_C
    if clean == "rdm":
        if not rdm_dir:
            raise ValueError("--clean rdm needs --rdm_dir (the out_dir of train_rdm)")
        rdm = RDM().to(device)
        rdm.load_state_dict(torch.load(os.path.join(rdm_dir, "rdm.pth"), map_location=device, weights_only=True)["model"])
        rdm.eval()
        c = json.load(open(os.path.join(rdm_dir, "rdm_config.json")))["c_target"]
    elif clean == "none" and target == "stable":
        print("note: --clean none with the stable target uses the c of the wavelet-cleaned images")
    if target == "old":
        model = load_old(checkpoint, device)
    else:
        model = load_stable(checkpoint, device)
        model.cfg.c_target = c

    wavelet_cfg = Config()

    @torch.no_grad()
    def enhance(image):
        if clean == "rdm":
            J = rdm(image)
        elif clean == "wavelet":
            J = clean_input(image, wavelet_cfg)
        else:
            J = image
        out = model(J)
        return exposure_hold(out["R"].clamp(0.0, 1.0), out["R_start"]), J

    return enhance


def run_folder(enhance, input_dir, output_dir, device, high_dir=None, save_clean_dir=None, keep_format=False):
    """Enhances every image of input_dir and saves PNG files (keep_format=True: the input's own file name and format). Returns (number of images, PSNR, SSIM); PSNR / SSIM are None without high_dir."""
    for d in (output_dir, save_clean_dir):
        if d:
            os.makedirs(d, exist_ok=True)
    names = list_names(input_dir)
    refs = None
    if high_dir:
        high = list_names(high_dir)
        if len(high) != len(names):
            raise RuntimeError(f"{len(names)} input images but {len(high)} reference images")
        refs = dict(zip(names, names if set(names) == set(high) else high))      # different names: pair by sorted order
    ps, ss = [], []
    for n in names:
        out, J = enhance(load_image(os.path.join(input_dir, n)).unsqueeze(0).to(device))
        u8 = to_uint8(out)
        png = os.path.splitext(n)[0] + ".png"
        Image.fromarray(u8).save(os.path.join(output_dir, n if keep_format else png))
        if save_clean_dir:
            Image.fromarray(to_uint8(J)).save(os.path.join(save_clean_dir, png))
        if refs:
            psnr, ssim = score(u8, load_image(os.path.join(high_dir, refs[n])).unsqueeze(0).to(device), device)
            ps.append(psnr)
            ss.append(ssim)
    return len(names), (float(np.mean(ps)) if ps else None), (float(np.mean(ss)) if ss else None)


def main():
    p = argparse.ArgumentParser(description="Enhance a folder: fixing_model_phase weights + chosen cleaning + chosen target")
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--clean", choices=("none", "wavelet", "rdm"), default="rdm")
    p.add_argument("--target", choices=("stable", "old"), default="stable")
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--rdm_dir", default=None)
    p.add_argument("--high_dir", default=None, help="references, scoring only")
    p.add_argument("--save_clean_dir", default=None, help="also save the image after the cleaning step")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    enhance = build(a.clean, a.target, a.checkpoint, a.rdm_dir, device)
    n, psnr, ssim = run_folder(enhance, a.input_dir, a.output_dir, device, a.high_dir, a.save_clean_dir)
    print(f"clean={a.clean} target={a.target}: {n} images -> {a.output_dir}")
    if psnr is not None:
        print(f"PSNR {psnr:.4f}  SSIM {ssim:.4f}  ({n} images, RGB, native size, 8-bit)")


if __name__ == "__main__":
    main()
