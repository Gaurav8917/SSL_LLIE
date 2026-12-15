"""Evaluate a Phase 6 checkpoint on a paired set; the enhanced image is R.
  python -m hidden_markov_rule_version.evaluate --checkpoint <run>/best.pth --low_dir ... --high_dir ... [--size 256] [--save_dir out]"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402
from s2unet.utils import AverageMeter, psnr, save_image, ssim  # noqa: E402

from .config import Phase6Config
from .model import Phase6Net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=256, help="0 = native resolution")
    p.add_argument("--save_dir", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_color_balance", default=None, choices=[None, "none", "gray_world", "gray_world_luma"],
                   help="override the output colour balance stored in the run's config (None = use the stored value)")
    p.add_argument("--out_detail", default=None, choices=[None, "none", "cored", "cored_luma"],
                   help="override the output detail step stored in the run's config (None = use the stored value)")
    p.add_argument("--out_exposure", default=None, choices=[None, "none", "hold"],
                   help="override the output exposure step stored in the run's config (None = use the stored value)")
    a = p.parse_args()
    cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase6"])
    if a.out_color_balance is not None:
        cfg.out_color_balance = a.out_color_balance
    if a.out_exposure is not None:
        cfg.out_exposure = a.out_exposure
    if a.out_detail is not None:
        cfg.out_detail = a.out_detail
    dev = torch.device(a.device)
    model = Phase6Net(cfg).to(dev)
    model.load_state_dict(torch.load(a.checkpoint, map_location=dev)["model"])
    model.eval()
    m = {k: AverageMeter() for k in ("psnr_rgb", "ssim_rgb", "psnr_y", "ssim_y")}
    for batch in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
        low, high = batch["low"].to(dev), batch["high"].to(dev)
        enh = model.enhance(low)
        for k, f, mode in (("psnr_rgb", psnr, "rgb"), ("ssim_rgb", ssim, "rgb"), ("psnr_y", psnr, "y"), ("ssim_y", ssim, "y")):
            m[k].update(f(enh[0], high[0], mode))
        if a.save_dir:
            os.makedirs(a.save_dir, exist_ok=True)
            save_image(enh[0], os.path.join(a.save_dir, batch["name"][0]))
    print({k: round(v.avg, 4) for k, v in m.items()})


if __name__ == "__main__":
    main()
