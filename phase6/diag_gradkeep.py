"""Measurement only (no training, nothing is chosen from it): how much strong luma edge does the network lose?
Option A of the gradient-keeping term:  term = mean( M * relu( g(Y_start) - g(Y) ) ),
  Y = BT.601 luma, g = |difference| to the right neighbour and to the lower neighbour, M = 1 where g(Y_start) > tau,
  tau = r_smooth_c * sigma_hat * F / L0 (the noise level of R_start, the same c as the tanh-TV / split Loss 4; averaged over the two pixels of a difference).
The reference image is used ONLY to read the scale of the numbers, not to set any constant.
  python -m phase6.diag_gradkeep --checkpoint <run>/last.pth --low_dir <eval15>/low --high_dir <eval15>/high [--size 0]"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402

from .config import Phase6Config
from .losses import _amplified_noise_scale
from .model import Phase6Net, luma_bt601


def _pairs(Y, tau):
    """(difference size, tau of the pair) for the two directions."""
    dx = (Y[..., :, 1:] - Y[..., :, :-1]).abs()
    dy = (Y[..., 1:, :] - Y[..., :-1, :]).abs()
    tx = 0.5 * (tau[..., :, 1:] + tau[..., :, :-1])
    ty = 0.5 * (tau[..., 1:, :] + tau[..., :-1, :])
    return (dx, tx), (dy, ty)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=0, help="0 = native resolution")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase6"])
    dev = torch.device(a.device)
    model = Phase6Net(cfg).to(dev)
    model.load_state_dict(torch.load(a.checkpoint, map_location=dev)["model"])
    model.eval()
    s = dict.fromkeys(("n", "nM", "gs_M", "gR_M", "gref_M", "lossR", "lossref", "gs_out", "gR_out", "gref_out"), 0.0)
    edges = [(0.5, 1.0), (0.25, 0.5), (0.125, 0.25), (0.0, 0.125)]       # bands of g(Y_start) as fractions of tau, fixed in advance (powers of 2)
    band = [dict.fromkeys(("n", "gs", "gR", "gref"), 0.0) for _ in edges]
    nband = [dict.fromkeys(("n", "gs", "gR", "gref"), 0.0) for _ in edges]   # same bands, gradients divided by the mean luma of their own image
    nin = dict.fromkeys(("gs", "gR", "gref"), 0.0)                              # same, inside M
    lum = dict.fromkeys(("s", "R", "ref", "imgs"), 0.0)
    with torch.no_grad():
        for batch in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
            low, high = batch["low"].to(dev), batch["high"].to(dev)
            out = model(low)
            tau = _amplified_noise_scale(cfg, out)
            Ys, Y, Yr = luma_bt601(out["R_start"]), luma_bt601(out["R"].clamp(0, 1)), luma_bt601(high)
            ms, mR, mr = Ys.mean().item(), Y.mean().item(), Yr.mean().item()
            lum["s"] += ms; lum["R"] += mR; lum["ref"] += mr; lum["imgs"] += 1
            for (ds, t), (dR, _), (dr, _) in zip(_pairs(Ys, tau), _pairs(Y, tau), _pairs(Yr, tau)):
                M = (ds > t).float()
                nin["gs"] += (ds * M).sum().item() / ms
                nin["gR"] += (dR * M).sum().item() / mR
                nin["gref"] += (dr * M).sum().item() / mr
                for b, nb, (lo, hi) in zip(band, nband, edges):
                    B = ((ds >= lo * t) & (ds < hi * t)).float()
                    nb["n"] += B.sum().item()
                    nb["gs"] += (ds * B).sum().item() / ms
                    nb["gR"] += (dR * B).sum().item() / mR
                    nb["gref"] += (dr * B).sum().item() / mr
                    b["n"] += B.sum().item()
                    b["gs"] += (ds * B).sum().item()
                    b["gR"] += (dR * B).sum().item()
                    b["gref"] += (dr * B).sum().item()
                s["n"] += ds.numel()
                s["nM"] += M.sum().item()
                s["gs_M"] += (ds * M).sum().item()
                s["gR_M"] += (dR * M).sum().item()
                s["gref_M"] += (dr * M).sum().item()
                s["lossR"] += (M * (ds - dR).clamp_min(0)).sum().item()
                s["lossref"] += (M * (ds - dr).clamp_min(0)).sum().item()
                s["gs_out"] += (ds * (1 - M)).sum().item()
                s["gR_out"] += (dR * (1 - M)).sum().item()
                s["gref_out"] += (dr * (1 - M)).sum().item()
    n, nM = s["n"], max(s["nM"], 1.0)
    print(f"pixels (difference pairs, both directions): {int(n)};  in the mask M (R_start luma gradient > tau): {s['nM'] / n * 100:.2f} %")
    print(f"INSIDE M, mean luma gradient:  R_start {s['gs_M'] / nM:.4f} | network output R {s['gR_M'] / nM:.4f} | reference {s['gref_M'] / nM:.4f}")
    print(f"INSIDE M, share kept:  R / R_start = {s['gR_M'] / s['gs_M']:.3f} | reference / R_start = {s['gref_M'] / s['gs_M']:.3f}")
    print(f"Option A term (mean over ALL pixels):  R_start {0.0:.5f} (exactly 0 by definition) | R {s['lossR'] / n:.5f} | reference {s['lossref'] / n:.5f}")
    no = max(n - s["nM"], 1.0)
    print(f"OUTSIDE M, mean luma gradient:  R_start {s['gs_out'] / no:.4f} | R {s['gR_out'] / no:.4f} | reference {s['gref_out'] / no:.4f}")
    print("BELOW tau, bands of the R_start luma gradient (fractions of tau):  share of pixels | mean gradient R_start, R, reference | kept R/R_start, reference/R_start")
    for b, (lo, hi) in zip(band, edges):
        m = max(b["n"], 1.0)
        print(f"  {lo:5.3f} - {hi:5.3f} tau: {b['n'] / n * 100:6.2f} % | {b['gs'] / m:.4f} {b['gR'] / m:.4f} {b['gref'] / m:.4f} | {b['gR'] / max(b['gs'], 1e-12):.3f} {b['gref'] / max(b['gs'], 1e-12):.3f}")
    k = max(lum["imgs"], 1.0)
    print(f"EXPOSURE: mean luma over the images:  R_start {lum['s'] / k:.4f} | R {lum['R'] / k:.4f} | reference {lum['ref'] / k:.4f}")
    print("SAME TABLE, every gradient divided by the mean luma of its own image (removes the exposure difference); mean normalised gradient | ratio R/reference:")
    print(f"  inside M:  R_start {nin['gs'] / nM:.4f}  R {nin['gR'] / nM:.4f}  reference {nin['gref'] / nM:.4f} | R/reference {nin['gR'] / max(nin['gref'], 1e-12):.3f}")
    for nb, (lo, hi) in zip(nband, edges):
        m = max(nb["n"], 1.0)
        print(f"  {lo:5.3f} - {hi:5.3f} tau:  R_start {nb['gs'] / m:.4f}  R {nb['gR'] / m:.4f}  reference {nb['gref'] / m:.4f} | R/reference {nb['gR'] / max(nb['gref'], 1e-12):.3f}")
    print("Note: the reference has its own exposure, so its gradients are on another scale than R's; read it as a rough guide only.")


if __name__ == "__main__":
    main()
