"""The authors' evaluation protocol for LOL (read from github.com/J-Liu-DL/S2UNet: test.py, dataset.py, evaluate.py):
  test.py:     the network runs on the NATIVE image (no resize); the output R is clamped to [0,1] and saved as 8-bit:
               (tensor * 255).clip(0, 255).astype('uint8')   <- truncation, not rounding
  evaluate.py: enhanced image and ground truth are opened as RGB, ToTensor() -> [0,1]; images are paired by sorted file name (by index);
               torchmetrics PeakSignalNoiseRatio(data_range=1.0) and StructuralSimilarityIndexMeasure(data_range=1.0), per image, then the mean.
This script does exactly that, in two modes:
  generate + score one of our checkpoints:   python -m hidden_markov_rule_version.eval_official --checkpoint <run>/last.pth --low_dir .../eval15/low --high_dir .../eval15/high [--out_exposure hold] [--save_dir out]
  only score a folder of enhanced images:    python -m hidden_markov_rule_version.eval_official --score_dir <enhanced> --high_dir .../eval15/high
Nothing is chosen from it; the reference only scores."""
import argparse
import json
import os
import tempfile

import numpy as np
import torch
from PIL import Image
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def save_like_authors(R: torch.Tensor, path: str):
    """R (1,3,H,W) in [0,1] -> uint8 file exactly as the authors' test.py (truncation after *255)."""
    t = R.squeeze(0).cpu().clamp(0, 1)
    arr = (t.numpy() * 255.0).clip(0, 255).astype("uint8").transpose(1, 2, 0)
    Image.fromarray(arr).save(path)


def score_folder(enh_dir: str, gt_dir: str, device="cpu", verbose=True):
    enh, gts = _files(enh_dir), _files(gt_dir)
    if len(enh) != len(gts):
        raise RuntimeError(f"{len(enh)} enhanced images but {len(gts)} ground-truth images")
    psnr_m = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_m = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    to_t = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)   # = ToTensor()
    ps, ss = [], []
    for e, g in zip(enh, gts):
        a, b = to_t(e), to_t(g)
        ps.append(psnr_m(a, b).item()); ss.append(ssim_m(a, b).item())
        if verbose:
            print(f"  {os.path.basename(e):12s} vs {os.path.basename(g):12s}  PSNR {ps[-1]:.3f}  SSIM {ss[-1]:.4f}")
    print(f"AUTHORS' PROTOCOL (native, RGB, torchmetrics data_range 1.0, 8-bit files), {len(ps)} images:  PSNR {np.mean(ps):.4f}  SSIM {np.mean(ss):.4f}   (paper LOL: 20.43 / 0.788)")
    return float(np.mean(ps)), float(np.mean(ss))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--low_dir", default=None)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--score_dir", default=None, help="only score this folder of enhanced images")
    p.add_argument("--save_dir", default=None)
    p.add_argument("--out_exposure", default=None, choices=[None, "none", "hold"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    if a.score_dir:
        score_folder(a.score_dir, a.high_dir, a.device, not a.quiet)
        return
    from . import _BASE  # noqa: F401
    from .config import Phase6Config
    from .model import Phase6Net
    cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase6"])
    if a.out_exposure is not None:
        cfg.out_exposure = a.out_exposure
    dev = torch.device(a.device)
    model = Phase6Net(cfg).to(dev)
    model.load_state_dict(torch.load(a.checkpoint, map_location=dev)["model"])
    model.eval()
    out_dir = a.save_dir or tempfile.mkdtemp(prefix="p6_enh_")
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        for f in _files(a.low_dir):
            x = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            save_like_authors(model.enhance(x).clamp(0, 1), os.path.join(out_dir, os.path.basename(f)))
    print(f"out_exposure {cfg.out_exposure}; enhanced images written to {out_dir}")
    score_folder(out_dir, a.high_dir, a.device, not a.quiet)


if __name__ == "__main__":
    main()
