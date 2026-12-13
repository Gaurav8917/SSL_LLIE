"""Score R_start (the start state, BEFORE the network) on a paired set: what the formula gives without any training.
Same metrics and the same code path as phase6.evaluate (PSNR / SSIM on RGB and on Y). Nothing is chosen from it.
  python -m phase6.eval_start --low_dir .../eval15/low --high_dir .../eval15/high [--size 0] [--target arctan]"""
import argparse

import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402
from s2unet.utils import AverageMeter, psnr, ssim  # noqa: E402

from .config import Phase6Config
from .prep import build_start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=0, help="0 = native resolution")
    p.add_argument("--target", default="arctan", choices=["he", "arctan"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = Phase6Config(target=a.target)
    dev = torch.device(a.device)
    m = {k: AverageMeter() for k in ("psnr_rgb", "ssim_rgb", "psnr_y", "ssim_y")}
    for batch in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
        low, high = batch["low"].to(dev), batch["high"].to(dev)
        enh = build_start(low, cfg)["R_start"].clamp(0.0, 1.0)
        for k, f, mode in (("psnr_rgb", psnr, "rgb"), ("ssim_rgb", ssim, "rgb"), ("psnr_y", psnr, "y"), ("ssim_y", ssim, "y")):
            m[k].update(f(enh[0], high[0], mode))
    print(f"R_start (target={a.target}, size={a.size or 'native'}):", {k: round(v.avg, 4) for k, v in m.items()})


if __name__ == "__main__":
    main()
