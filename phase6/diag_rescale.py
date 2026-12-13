"""What-if (no training, reference-free correction; the reference only scores): rescale the trained model's output R per image so its
mean BT.601 luma equals the mean luma of R_start (the formula's exposure). Shows how much of the score the network's brightness drift costs.
Prints R as is, R rescaled to R_start's mean luma, and R_start, all with the same PSNR / SSIM code as phase6.evaluate.
  python -m phase6.diag_rescale --checkpoint <run>/last.pth --low_dir .../eval15/low --high_dir .../eval15/high [--size 0]"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402
from s2unet.utils import AverageMeter, psnr, ssim  # noqa: E402

from .config import Phase6Config
from .model import Phase6Net, luma_bt601
from .prep import build_start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase6"])
    dev = torch.device(a.device)
    model = Phase6Net(cfg).to(dev)
    model.load_state_dict(torch.load(a.checkpoint, map_location=dev)["model"])
    model.eval()
    names = ("R (as trained)", "R rescaled to R_start mean luma", "R_start (formula only)")
    m = {n: {k: AverageMeter() for k in ("psnr_rgb", "ssim_rgb", "psnr_y", "ssim_y")} for n in names}
    with torch.no_grad():
        for batch in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
            low, high = batch["low"].to(dev), batch["high"].to(dev)
            Rs = build_start(low, cfg)["R_start"].clamp(0, 1)
            R = model.enhance(low).clamp(0, 1)
            gain = luma_bt601(Rs).mean() / luma_bt601(R).mean().clamp_min(1e-6)
            Rr = (R * gain).clamp(0, 1)
            for n, e in zip(names, (R, Rr, Rs)):
                for k, f, mode in (("psnr_rgb", psnr, "rgb"), ("ssim_rgb", ssim, "rgb"), ("psnr_y", psnr, "y"), ("ssim_y", ssim, "y")):
                    m[n][k].update(f(e[0], high[0], mode))
    for n in names:
        print(f"{n:34s}", {k: round(v.avg, 4) for k, v in m[n].items()})


if __name__ == "__main__":
    main()
