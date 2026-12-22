"""No-reference metrics of Table V of S2UNet (Liu et al., IEEE TIP 2026) for the unpaired datasets (LIME, MEF, NPE, DICM, VV):
NIQE, PI, BRISQUE and LOE. LOWER IS BETTER for all four.

  NIQE, BRISQUE, PI : the `pyiqa` package (pip install pyiqa; the pretrained parameters are downloaded on first use, so internet is needed).
                      PI = 0.5 * ((10 - NRQM) + NIQE)  (PIRM 2018 definition, as implemented in pyiqa; its NIQE crops 4 border pixels).
  LOE               : written here from Wang et al., IEEE TIP 2013 (lightness order error), with the INPUT (low-light) image as the reference.

NOTE: NIQE / BRISQUE / PI numbers depend on the implementation (MATLAB vs pyiqa) and LOE on the down-sampling choice. The paper does not say which
code it used, so numbers must be compared only with outputs of other methods scored by THIS code, never with the numbers printed in a paper.

  python -m fixing_model_phase.metrics_noref --enhanced_dir <enhanced images> --input_dir <the original low-light images> --csv scores.csv
Images are paired by file name WITHOUT the extension (inference.py writes .png, the inputs may be .jpg)."""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as Fn

from .data import list_names, load_image

ALL_METRICS = ("niqe", "pi", "brisque", "loe")


@torch.no_grad()
def loe(low: torch.Tensor, enhanced: torch.Tensor, short_side: int = 50, chunk: int = 1024) -> float:
    """Lightness order error (Wang et al. 2013). low, enhanced: (3,H,W) in [0,1], same size.
    L = max over R, G, B. Both maps are down-sampled by r = short_side / min(H, W) (the paper uses 50) to keep the O(M^2) comparison small.
    For every pixel x:  RD(x) = number of pixels y for which the lightness order of (x, y) differs between the input and the enhanced image,
    i.e. U(L(x), L(y)) XOR U(Le(x), Le(y)), with U(p, q) = 1 if p >= q.   LOE = mean over x of RD(x)  (not divided by M, as in the paper)."""
    L, Le = low.amax(dim=0, keepdim=True)[None], enhanced.amax(dim=0, keepdim=True)[None]
    h, w = L.shape[-2:]
    r = short_side / min(h, w)
    size = (max(1, int(round(h * r))), max(1, int(round(w * r))))
    if r < 1.0:                                         # down-sample (bicubic with anti-aliasing); never up-sample
        L = Fn.interpolate(L, size=size, mode="bicubic", antialias=True, align_corners=False)
        Le = Fn.interpolate(Le, size=size, mode="bicubic", antialias=True, align_corners=False)
    L, Le = L.flatten(), Le.flatten()
    m, total = L.numel(), 0.0
    for i in range(0, m, chunk):                        # rows of the M x M comparison, in chunks (memory)
        u = L[i:i + chunk, None] >= L[None, :]
        ue = Le[i:i + chunk, None] >= Le[None, :]
        total += (u ^ ue).sum().item()
    return total / m


def score_folder(enhanced_dir, input_dir, metrics=ALL_METRICS, device="cpu", csv_path=None):
    """Scores every image of enhanced_dir; returns {metric: mean}. input_dir is only needed for LOE."""
    import pyiqa
    if "loe" in metrics and not input_dir:
        raise ValueError("LOE needs --input_dir (the original low-light images)")
    models = {m: pyiqa.create_metric(m, device=device) for m in metrics if m != "loe"}
    inputs = {os.path.splitext(n)[0]: n for n in list_names(input_dir)} if input_dir else {}
    names, rows = list_names(enhanced_dir), []
    for n in names:
        stem = os.path.splitext(n)[0]
        x = load_image(os.path.join(enhanced_dir, n)).unsqueeze(0).to(device)
        row = {"image": n}
        for m, model in models.items():
            row[m] = float(model(x))
        if "loe" in metrics:
            if stem not in inputs:
                raise FileNotFoundError(f"no input image named {stem}.* in {input_dir}")
            low = load_image(os.path.join(input_dir, inputs[stem])).to(device)
            row["loe"] = loe(low, x[0])
        rows.append(row)
    mean = {m: float(np.mean([r[m] for r in rows])) for m in metrics}
    if csv_path:
        with open(csv_path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=["image", *metrics])
            wr.writeheader()
            wr.writerows(rows)
            wr.writerow({"image": "MEAN", **mean})
    print(f"{len(rows)} images | " + "  ".join(f"{m.upper()} {mean[m]:.4f}" for m in metrics) + "   (lower is better)")
    return mean


def main():
    p = argparse.ArgumentParser(description="No-reference metrics (NIQE, PI, BRISQUE, LOE) of a folder of enhanced images")
    p.add_argument("--enhanced_dir", required=True)
    p.add_argument("--input_dir", default=None, help="original low-light images (needed for LOE)")
    p.add_argument("--metrics", nargs="+", default=list(ALL_METRICS), choices=ALL_METRICS)
    p.add_argument("--csv", default=None, help="write the per-image scores and the mean to this CSV file")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    score_folder(a.enhanced_dir, a.input_dir, tuple(a.metrics), a.device, a.csv)


if __name__ == "__main__":
    main()
