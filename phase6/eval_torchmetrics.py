"""Score a Phase 6 checkpoint with torchmetrics PSNR / SSIM on the full RGB image (per image, then the mean over images), next to our own metric code.
Reason: basepaper/evaluate.py states that the authors' evaluate.py uses torchmetrics PSNR/SSIM on the full RGB image at native resolution
(source of that sentence not known to me). torchmetrics defaults differ from ours in one respect that can matter: data_range. Both are printed:
  data_range = 1.0       (fixed; the image range [0, 1])
  data_range inferred    (PSNR: the target's own min..max per image; SSIM: torchmetrics' own inference from the two images)
  python -m phase6.eval_torchmetrics --checkpoint <run>/last.pth --low_dir .../eval15/low --high_dir .../eval15/high [--size 0] [--out_exposure hold]"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402
from s2unet.utils import AverageMeter, psnr, ssim  # noqa: E402
from torchmetrics.functional.image import peak_signal_noise_ratio as tm_psnr, structural_similarity_index_measure as tm_ssim  # noqa: E402

from .config import Phase6Config
from .model import Phase6Net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=0, help="0 = native resolution")
    p.add_argument("--out_exposure", default=None, choices=[None, "none", "hold"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase6"])
    if a.out_exposure is not None:
        cfg.out_exposure = a.out_exposure
    dev = torch.device(a.device)
    model = Phase6Net(cfg).to(dev)
    model.load_state_dict(torch.load(a.checkpoint, map_location=dev)["model"])
    model.eval()
    names = ("ours psnr", "ours ssim", "tm psnr (range 1.0)", "tm ssim (range 1.0)", "tm psnr (range inferred)", "tm ssim (range inferred)")
    m = {n: AverageMeter() for n in names}
    for batch in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
        low, high = batch["low"].to(dev), batch["high"].to(dev)
        enh = model.enhance(low).clamp(0, 1)
        m["ours psnr"].update(psnr(enh[0], high[0], "rgb"))
        m["ours ssim"].update(ssim(enh[0], high[0], "rgb"))
        m["tm psnr (range 1.0)"].update(float(tm_psnr(enh, high, data_range=1.0)))
        m["tm ssim (range 1.0)"].update(float(tm_ssim(enh, high, data_range=1.0)))
        m["tm psnr (range inferred)"].update(float(tm_psnr(enh, high, data_range=(float(high.min()), float(high.max())))))
        m["tm ssim (range inferred)"].update(float(tm_ssim(enh, high)))
    print(f"size {a.size or 'native'}, out_exposure {cfg.out_exposure}, RGB, mean over images:")
    for n in names:
        print(f"  {n:28s} {m[n].avg:.4f}")


if __name__ == "__main__":
    main()
