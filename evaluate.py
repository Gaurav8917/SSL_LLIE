"""
Evaluation.

Paper, Sec. IV-A3:
    paired datasets  -> PSNR and SSIM
    unpaired datasets -> NIQE, PI, BRISQUE, LOE

PSNR, SSIM and LOE are implemented here.  NIQE, PI and BRISQUE are NOT: they
depend on pretrained natural-scene-statistics models whose official MATLAB
implementations are the reference ones, and guessing a Python substitute would
produce numbers that are not comparable with the paper's table.  Use the
authors' own evaluation protocol for those three (see EXPLANATION.txt 6.7).

Example
-------
python evaluate.py --checkpoint runs/s2unet/best.pth ^
    --low_dir data/LOL/eval15/low --high_dir data/LOL/eval15/high ^
    --save_dir results/LOL
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import get_config
from s2unet.dataset import PairedTestDataset, UnpairedTestDataset
from s2unet.model import S2UNet
from s2unet.utils import (AverageMeter, load_checkpoint, psnr, save_image,
                          set_seed, ssim)


def lightness_order_error(enhanced: torch.Tensor, original: torch.Tensor,
                          down: int = 50) -> float:
    """LOE of Wang et al. (paper reference [12]).

    Lower is better.  The relative order of the lightness between every pair of
    down-sampled pixels is compared between the original and the enhanced
    image; LOE is the fraction of inverted orders, expressed per pixel.

    enhanced, original: (3, H, W) in [0, 1].
    """
    def lightness(x):
        return torch.amax(x, dim=0).cpu().numpy().astype(np.float64)

    le, lo = lightness(enhanced), lightness(original)
    h, w = le.shape
    step_h = max(1, h // down)
    step_w = max(1, w // down)
    le = le[::step_h, ::step_w].ravel()
    lo = lo[::step_h, ::step_w].ravel()

    order_e = le[:, None] >= le[None, :]
    order_o = lo[:, None] >= lo[None, :]
    return float(np.mean(order_e != order_o) * 1000.0)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate S2UNet")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", default=None,
                   help="normal-light references; omit for unpaired datasets")
    p.add_argument("--save_dir", default=None,
                   help="where to write the enhanced images")
    p.add_argument("--size", type=int, default=0,
                   help="0 (default) keeps the native resolution, which is "
                        "what the authors' released test.py does; pass 256 to "
                        "evaluate at the training resolution instead")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    set_seed(cfg.train.seed)
    device = torch.device(args.device)
    size = args.size if args.size and args.size > 0 else None

    model = S2UNet(cfg).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    paired = args.high_dir is not None
    dataset = (PairedTestDataset(args.low_dir, args.high_dir, size=size)
               if paired else UnpairedTestDataset(args.low_dir, size=size))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    meters = {k: AverageMeter() for k in
              ("psnr_rgb", "ssim_rgb", "psnr_y", "ssim_y", "loe",
               "psnr_gain", "gain")}
    rows = []

    for batch in tqdm(loader, desc="evaluating"):
        low = batch["low"].to(device)
        name = batch["name"][0]
        enhanced = model.enhance(low)

        if args.save_dir:
            save_image(enhanced[0], os.path.join(args.save_dir, name))

        loe = lightness_order_error(enhanced[0], low[0])
        meters["loe"].update(loe)
        row = {"name": name, "loe": loe}

        if paired:
            high = batch["high"].to(device)
            # Brightness-invariant PSNR: the best single gain per image.  On
            # LOL the correct output brightness is not inferable from the input
            # (the best predictor from any input statistic scores below the
            # histogram prior), so raw PSNR partly measures how well a method's
            # brightness prior happens to match the dataset.  psnr_gain removes
            # that factor and reports structure/colour quality alone.
            p = torch.clamp(enhanced[0], 0, 1)
            g = float((p * high[0]).sum() / (p * p).sum().clamp_min(1e-8))
            pg = psnr(torch.clamp(p * g, 0, 1), high[0])
            meters["gain"].update(g)
            meters["psnr_gain"].update(pg)
            row["psnr_gain"] = pg
            row["gain"] = g
            for key, fn, ch in (("psnr_rgb", psnr, "rgb"),
                                ("ssim_rgb", ssim, "rgb"),
                                ("psnr_y", psnr, "y"),
                                ("ssim_y", ssim, "y")):
                value = fn(enhanced[0], high[0], ch)
                meters[key].update(value)
                row[key] = value
        rows.append(row)

    print("\nPer-image results")
    print("-" * 78)
    if paired:
        print(f"{'image':<16}{'PSNR(RGB)':>11}{'SSIM(RGB)':>11}"
              f"{'PSNR(Y)':>10}{'SSIM(Y)':>10}{'PSNRgain':>10}{'gain':>7}"
              f"{'LOE':>9}")
        for r in rows:
            print(f"{r['name']:<16}{r['psnr_rgb']:>11.3f}{r['ssim_rgb']:>11.4f}"
                  f"{r['psnr_y']:>10.3f}{r['ssim_y']:>10.4f}"
                  f"{r['psnr_gain']:>10.3f}{r['gain']:>7.2f}{r['loe']:>9.2f}")
        print("-" * 78)
        print(f"{'AVERAGE':<16}{meters['psnr_rgb'].avg:>11.3f}"
              f"{meters['ssim_rgb'].avg:>11.4f}{meters['psnr_y'].avg:>10.3f}"
              f"{meters['ssim_y'].avg:>10.4f}{meters['psnr_gain'].avg:>10.3f}"
              f"{meters['gain'].avg:>7.2f}{meters['loe'].avg:>9.2f}")
    else:
        print(f"{'image':<40}{'LOE':>12}")
        for r in rows:
            print(f"{r['name']:<40}{r['loe']:>12.2f}")
        print("-" * 78)
        print(f"{'AVERAGE':<40}{meters['loe'].avg:>12.2f}")

    print("\nPaper, Table V, LOL: PSNR 20.43 / SSIM 0.788.")
    print("The authors' evaluate.py uses torchmetrics PSNR/SSIM on the full "
          "RGB image at its native resolution, so PSNR(RGB) and SSIM(RGB) "
          "above are the columns to compare against. PSNR(Y)/SSIM(Y) are "
          "reported only for convenience; they read several dB higher and are "
          "NOT the paper's convention.")


if __name__ == "__main__":
    main()
