"""Measurement before any training (option C, coherence-gated smoothness). Does the structure-tensor coherence of R_start separate
medium-size real detail from flat grain?  Gate a = 1 - coherence (smoothing weight of the luma part of Loss 4; floor = amplified noise c / r_smooth_c).
The reference is used ONLY to say which pixels are 'flat' and which carry medium detail (bands of the reference's own gradient, per image:
below its median, median-90th percentile, 90th-99th, above the 99th; gradient = |diff right| + |diff down| of the BT.601 luma divided by the image's mean luma).
Per band: mean coherence and mean gate a of R_start (a reference-free quantity), averaged over the images.
Rule fixed in advance: go on to a training run only if the mean gate in the median-90% band is at least 0.10 LOWER than in the below-median band.
  python -m phase6.diag_coherence --checkpoint <run>/last.pth --low_dir .../eval15/low --high_dir .../eval15/high"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402

from .config import Phase6Config
from .losses import _amplified_noise_scale, structure_coherence
from .prep import build_start

BANDS = ("below median", "median - 90%", "90% - 99%", "above 99%")


def luma(x):
    return 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=0)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase6"])
    dev = torch.device(a.device)
    coh_b, gate_b, share_b, rows = [], [], [], []
    with torch.no_grad():
        for b in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
            low, high = b["low"].to(dev), b["high"].to(dev)
            st = build_start(low, cfg)
            c = _amplified_noise_scale(cfg, st)
            coh = structure_coherence(luma(st["R_start"].clamp(0, 1)), c / cfg.r_smooth_c, cfg.gate_sigma)
            gate = 1.0 - coh
            Yr = luma(high)
            Yr = Yr / Yr.mean().clamp_min(1e-6)
            g = (Yr[..., :, 1:] - Yr[..., :, :-1]).abs()[..., :-1, :] + (Yr[..., 1:, :] - Yr[..., :-1, :]).abs()[..., :, :-1]
            cm, gm = coh[..., :-1, :-1], gate[..., :-1, :-1]
            q = torch.quantile(g.flatten()[:: max(1, g.numel() // 500_000)], torch.tensor([0.5, 0.9, 0.99], device=g.device))
            masks = [g <= q[0], (g > q[0]) & (g <= q[1]), (g > q[1]) & (g <= q[2]), g > q[2]]
            coh_b.append([cm[m].mean().item() for m in masks])
            gate_b.append([gm[m].mean().item() for m in masks])
            rows.append((b["name"][0], gate.mean().item(), (gate < 0.5).float().mean().item() * 100))
    coh_b, gate_b = np.array(coh_b), np.array(gate_b)
    print(f"gate = 1 - coherence of R_start (gate_sigma {cfg.gate_sigma}, floor = c / {cfg.r_smooth_c}); bands = the reference's gradient size per image")
    print(f"{'image':10s} {'mean gate':>10s} {'pixels gate<0.5 %':>18s}")
    for n, m, f in rows:
        print(f"{n:10s} {m:10.3f} {f:18.2f}")
    print("\nmean over the images, per band of the REFERENCE's gradient:")
    print(f"  {'band':14s} {'coherence':>10s} {'gate':>8s}")
    for i, n in enumerate(BANDS):
        print(f"  {n:14s} {coh_b[:, i].mean():10.3f} {gate_b[:, i].mean():8.3f}")
    d = gate_b[:, 0].mean() - gate_b[:, 1].mean()
    print(f"\ngate(below median) - gate(median-90%) = {d:+.3f}   (rule fixed in advance: go on to training only if >= +0.10)")
    print(f"mean gate over all pixels {np.mean([r[1] for r in rows]):.3f}  (1 = no relaxation anywhere)")
    print("RULE:", "PASS - coherence separates the medium band from the flat band" if d >= 0.10 else "FAIL - coherence does not separate them; do not train")


if __name__ == "__main__":
    main()
