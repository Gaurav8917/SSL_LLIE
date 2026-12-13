"""Measurement only: how large is the Poisson noise of the base (Eq. 9, I_n = P(s*I)/s) compared with the noise already in the images?
Immerkaer sigma_hat of the max-RGB map of I, and of Poisson(s*I)/s for several s (same estimator as the pipeline). Nothing is chosen from it.
  python -m phase6.diag_noise --low_dir .../our485/low --high_dir .../our485/high [--size 256] [--n 50]"""
import argparse

import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402

from .prep import immerkaer_sigma, max_rgb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=256, help="0 = native resolution")
    p.add_argument("--n", type=int, default=50, help="number of images")
    p.add_argument("--scales", type=float, nargs="+", default=[250.0, 1000.0, 4000.0])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    base, noisy, mean_v, cnt = [], {s: [] for s in a.scales}, [], 0
    for batch in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
        x = batch["low"]
        base.append(immerkaer_sigma(max_rgb(x)).item())
        mean_v.append(max_rgb(x).mean().item())
        for s in a.scales:
            noisy[s].append(immerkaer_sigma(max_rgb(torch.poisson(x.clamp_min(0) * s) / s)).item())
        cnt += 1
        if cnt >= a.n:
            break
    m = lambda v: sum(v) / len(v)
    print(f"{cnt} images, size {a.size or 'native'}; mean max-RGB brightness {m(mean_v):.4f}")
    print(f"sigma_hat of the image itself (real noise estimate): {m(base):.5f}")
    for s in a.scales:
        print(f"sigma_hat after Poisson(s={s:g}):  {m(noisy[s]):.5f}   ratio to the image's own sigma_hat: {m(noisy[s]) / m(base):.2f}")


if __name__ == "__main__":
    main()
