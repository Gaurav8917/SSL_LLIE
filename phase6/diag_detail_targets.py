"""Measurement only, BEFORE any training: are the noise-corrected statistics of R_start good pseudo-targets for the detail the output should keep?
Everything is on the BT.601 luma, native size, each image divided by its own mean luma (scale free). The reference is used ONLY to judge the targets.
Noise scale in R units: s = sigma_hat * F / L0 per pixel (= c / r_smooth_c; an approximation that has not been verified).
  LA  local std (7x7 window):  raw R_start | Lee target sqrt(max(var_loc(R_start) - s^2, 0)) | ours | S2UNet | reference
  LB  gradient magnitude g = |dx| + |dy|:  raw R_start | corrected sqrt(max(dx^2 - 2 s^2, 0)) + sqrt(max(dy^2 - 2 s^2, 0)) | ours | S2UNet | reference
      compared by the quantiles of g and by the 1-D Wasserstein distance (mean |difference of the sorted values|, on a 1000-point quantile grid) to the reference.
Both are also reported in three bands of the REFERENCE's gradient (below its median, median-90%, above 90%), because the gap we measured is in the medium band.
Rule fixed in advance (per loss): go on only if the corrected target is CLOSER to the reference than our output is, and its mean is at most 1.10 x the reference (not grain).
  python -m phase6.diag_detail_targets --checkpoint <run>/last.pth --low_dir .../eval15/low --high_dir .../eval15/high --dir_a <S2UNet out> --dir_b <our out>"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import uniform_filter

from . import _BASE  # noqa: F401
from .config import Phase6Config
from .prep import build_start

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
WIN = 7
QS = (50, 75, 90, 95, 99)


def _files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def luma_np(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def load_luma(p):
    return luma_np(np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0)


def local_var(Y):
    return np.maximum(uniform_filter(Y ** 2, WIN) - uniform_filter(Y, WIN) ** 2, 0.0)


def grads(Y):
    return np.abs(Y[:-1, 1:] - Y[:-1, :-1]), np.abs(Y[1:, :-1] - Y[:-1, :-1])      # dx, dy on the common (H-1, W-1) grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="only its config.json is read")
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--dir_a", required=True, help="S2UNet outputs")
    p.add_argument("--dir_b", required=True, help="our outputs")
    a = p.parse_args()
    cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(a.checkpoint), "config.json")))["phase6"])
    fl, fh, fa, fb = _files(a.low_dir), _files(a.high_dir), _files(a.dir_a), _files(a.dir_b)
    assert len(fl) == len(fh) == len(fa) == len(fb), "folder sizes differ"
    names = ["R_start raw", "Lee target", "ours", "S2UNet", "reference"]
    bands = ("below median", "median - 90%", "above 90%", "all pixels")
    LA = {n: [] for n in names}
    G = {n: [] for n in ["R_start raw", "corrected", "ours", "S2UNet", "reference"]}
    QG = {n: [] for n in G}
    W1 = {n: [] for n in G if n != "reference"}
    qgrid = np.linspace(0, 100, 1000)
    for l, h, ya, yb in zip(fl, fh, fa, fb):
        x = torch.from_numpy(np.asarray(Image.open(l).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            st = build_start(x, cfg)
        Ys = (0.299 * st["R_start"][:, :1] + 0.587 * st["R_start"][:, 1:2] + 0.114 * st["R_start"][:, 2:3]).clamp(0, 1)[0, 0].numpy().astype(np.float64)
        s = (st["sigma"].view(-1, 1, 1, 1) * st["F"] / st["L0"].clamp_min(cfg.eps_div))[0, 0].numpy().astype(np.float64)
        Yr, Ya, Yb = load_luma(h), load_luma(ya), load_luma(yb)
        m = {"R_start raw": Ys.mean(), "ours": Yb.mean(), "S2UNet": Ya.mean(), "reference": Yr.mean()}
        # ---- LA: local std, normalised by each image's own mean luma
        lee = np.sqrt(np.maximum(local_var(Ys) - s ** 2, 0.0))
        stds = {"R_start raw": np.sqrt(local_var(Ys)) / m["R_start raw"], "Lee target": lee / m["R_start raw"],
                "ours": np.sqrt(local_var(Yb)) / m["ours"], "S2UNet": np.sqrt(local_var(Ya)) / m["S2UNet"], "reference": np.sqrt(local_var(Yr)) / m["reference"]}
        # ---- LB: gradients on the common grid, normalised the same way
        gx, gy = grads(Ys)
        sc = s[:-1, :-1]
        gcorr = (np.sqrt(np.maximum(gx ** 2 - 2 * sc ** 2, 0)) + np.sqrt(np.maximum(gy ** 2 - 2 * sc ** 2, 0))) / m["R_start raw"]
        gg = {"R_start raw": (gx + gy) / m["R_start raw"], "corrected": gcorr}
        for key, Y in (("ours", Yb), ("S2UNet", Ya), ("reference", Yr)):
            dx, dy = grads(Y)
            gg[key] = (dx + dy) / m[key]
        q = np.percentile(gg["reference"], [50, 90])
        refmask = [gg["reference"] <= q[0], (gg["reference"] > q[0]) & (gg["reference"] <= q[1]), gg["reference"] > q[1], np.ones_like(gg["reference"], bool)]
        for n in names:
            v = stds[n][:-1, :-1]
            LA[n].append([v[mk].mean() for mk in refmask])
        for n in G:
            G[n].append([gg[n][mk].mean() for mk in refmask])
            QG[n].append(np.percentile(gg[n], QS))
        refq = np.percentile(gg["reference"], qgrid)
        for n in W1:
            W1[n].append(np.abs(np.percentile(gg[n], qgrid) - refq).mean())
    print(f"{len(fl)} images, luma normalised by each image's mean, noise scale s = sigma_hat * F / L0 (unverified approximation)\n")
    print(f"LA  mean local std ({WIN}x{WIN}) in bands of the reference's gradient, ratio to the reference in brackets")
    ref = np.maximum(np.mean(LA["reference"], axis=0), 1e-12)
    print(f"  {'':12s} " + " ".join(f"{b:>20s}" for b in bands))
    for n in names:
        mm = np.mean(LA[n], axis=0)
        print(f"  {n:12s} " + " ".join(f"{mm[i]:12.4f} ({mm[i] / ref[i]:5.2f})" for i in range(4)))
    t, o = np.mean(LA["Lee target"], axis=0)[3] / ref[3], np.mean(LA["ours"], axis=0)[3] / ref[3]
    okA = abs(t - 1) < abs(o - 1) and t <= 1.10
    print(f"  all pixels: target {t:.2f} x reference, ours {o:.2f} x reference  ->  LA rule: {'PASS' if okA else 'FAIL'}")
    print(f"\nLB  gradient g = |dx| + |dy|: mean in bands, ratio to the reference")
    refg = np.maximum(np.mean(G["reference"], axis=0), 1e-12)
    for n in G:
        mm = np.mean(G[n], axis=0)
        print(f"  {n:12s} " + " ".join(f"{mm[i]:12.4f} ({mm[i] / refg[i]:5.2f})" for i in range(4)))
    print("  quantiles of g (" + ", ".join(f"{q}%" for q in QS) + "), mean over images:")
    for n in G:
        print(f"  {n:12s} " + " ".join(f"{v:9.4f}" for v in np.mean(QG[n], axis=0)))
    print("  Wasserstein-1 distance to the reference's gradient distribution (smaller = closer):")
    for n in W1:
        print(f"  {n:12s} {np.mean(W1[n]):.4f}")
    tg, og = np.mean(G["corrected"], axis=0)[3] / refg[3], np.mean(G["ours"], axis=0)[3] / refg[3]
    okB = np.mean(W1["corrected"]) < np.mean(W1["ours"]) and tg <= 1.10
    print(f"  all pixels: corrected {tg:.2f} x reference, ours {og:.2f} x reference; W1 corrected {np.mean(W1['corrected']):.4f} vs ours {np.mean(W1['ours']):.4f}  ->  LB rule: {'PASS' if okB else 'FAIL'}")


if __name__ == "__main__":
    main()
