"""Evaluate a Phase 5 checkpoint on a paired set (PSNR / SSIM), optionally saving the enhanced images.

  python -m phase5.evaluate --checkpoint <run>/best.pth --low_dir ... --high_dir ... [--size 256] [--save_dir out]
The model settings are read from config.json in the checkpoint's folder. Use this for the external test sets;
do not use it to make training choices (v4 section 9).
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402
from s2unet.utils import AverageMeter, psnr, save_image, ssim  # noqa: E402

from .config import Phase5Config
from .model import Phase5Net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=256, help="0 = native resolution")
    p.add_argument("--save_dir", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = Phase5Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase5"])
    dev = torch.device(a.device)
    model = Phase5Net(cfg).to(dev)
    missing = model.load_state_dict(torch.load(a.checkpoint, map_location=dev)["model"], strict=False)
    if missing.missing_keys or missing.unexpected_keys:     # e.g. a checkpoint from before the enhancer existed
        print("WARNING loading checkpoint: missing", missing.missing_keys[:4], "unexpected", missing.unexpected_keys[:4])
    model.eval()
    loader = DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1)
    m = {k: AverageMeter() for k in ("psnr_rgb", "ssim_rgb", "psnr_y", "ssim_y")}
    for batch in loader:
        low, high = batch["low"].to(dev), batch["high"].to(dev)
        enh = model.enhance(low)
        m["psnr_rgb"].update(psnr(enh[0], high[0], "rgb")); m["ssim_rgb"].update(ssim(enh[0], high[0], "rgb"))
        m["psnr_y"].update(psnr(enh[0], high[0], "y")); m["ssim_y"].update(ssim(enh[0], high[0], "y"))
        if a.save_dir:
            os.makedirs(a.save_dir, exist_ok=True)
            save_image(enh[0], os.path.join(a.save_dir, batch["name"][0]))
    print({k: round(v.avg, 4) for k, v in m.items()})


if __name__ == "__main__":
    main()
