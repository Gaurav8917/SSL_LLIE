"""Measurement only: where does the colour saturation / local contrast get lost?
Per image and averaged, for the stages  input | R_start (formula) | R (network, clamped) | R unclamped after the hold factor s | R after hold (clamped)
and the reference (a scale only; nothing is chosen from it):
  saturation  mean HSV saturation (max-min)/max over pixels with max > 0.02   (same definition as diag_contrast_sat)
  local       mean 15x15 local standard deviation of the BT.601 luma            (same as diag_contrast_sat)
Also per image: the hold factor s = meanluma(R_start)/meanluma(R) and the share of pixels where R*s goes above 1 (the clamp that follows).
Saturation does not change when all channels are scaled, so the 'unclamped' column shows the saturation the hold would give without the clamp:
a drop from 'unclamped' to 'after hold' is caused by the clamp alone.
  python -m phase6.diag_sat_stages --checkpoint <run>/last.pth --low_dir .../eval15/low --high_dir .../eval15/high"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402

from .config import Phase6Config
from .diag_contrast_sat import stats
from .model import Phase6Net, exposure_hold, luma_bt601


def _np(x):
    return x[0].clamp_min(0).permute(1, 2, 0).cpu().double().numpy()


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
    names = ["input", "R_start", "R", "R*s(unclamp)", "R after hold", "reference"]
    tab = {n: [] for n in names}
    extra = []
    print(f"{'image':10s} {'s':>6s} {'clipped%':>8s} | " + " | ".join(f"{n[:12]:>12s} sat  local" for n in names))
    with torch.no_grad():
        for b in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
            low, high = b["low"].to(dev), b["high"].to(dev)
            out = model(low)
            Rs = out["R_start"].clamp(0, 1)
            R = out["R"].clamp(0, 1)
            ys = luma_bt601(Rs).mean(dim=(1, 2, 3), keepdim=True)
            y = luma_bt601(R).mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
            s = (ys / y)
            Ru = R * s
            Rh = exposure_hold(R, out["R_start"])
            clip = (Ru.amax(1) > 1.0).float().mean().item() * 100
            st = [stats(_np(x)) for x in (low, Rs, R, Ru.clamp(0, 10), Rh, high)]   # unclamped scaled copy: saturation only (scale-free)
            for n, v in zip(names, st):
                tab[n].append(v)
            extra.append((s.item(), clip))
            print(f"{b['name'][0]:10s} {s.item():6.3f} {clip:8.2f} | " + " | ".join(f"{v[0]:16.3f}  {v[2]:.3f}" for v in st))
    print("\nmean over the images:  saturation | local contrast   (ratio to the reference)")
    ref = np.mean(tab["reference"], axis=0)
    for n in names:
        m = np.mean(tab[n], axis=0)
        print(f"  {n:14s} {m[0]:.3f} {m[2]:.3f}    ratio: {m[0] / ref[0]:.2f} {m[2] / ref[2]:.2f}")
    print(f"mean hold factor s {np.mean([e[0] for e in extra]):.3f}   mean clipped pixels after hold {np.mean([e[1] for e in extra]):.2f}%")
    print("(R*s(unclamp): local contrast is measured on the unclamped scaled image, so only its saturation column is meaningful for the clamp question)")


if __name__ == "__main__":
    main()
