"""Measurement only: is the noise of the images independent between neighbouring pixels (needed for Neighbor2Neighbor-style training)?
Noise proxy e = L0 - gaussian_blur(L0, sigma 2) (L0 = max-RGB), taken only in FLAT places (the gradient of the blurred L0 is below
0.5 x sigma_hat everywhere in the 5x5 window around the pixel). Normalised autocorrelation of e at lags 1, 2, 3 (horizontal and vertical).
CONTROL: the same procedure on white Gaussian noise (independent pixels) of the same shape and the same mask -> what "independent" gives through this filter.
Read: observed values clearly above the control mean spatially correlated noise. Nothing is chosen from it.
  python -m phase6.diag_noise_corr --low_dir .../our485/low --high_dir .../our485/high [--size 0|256] [--n 50]"""
import argparse

import torch
import torch.nn.functional as Fn
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402

from .model import gaussian_blur
from .prep import immerkaer_sigma, max_rgb


def _acorr_sums(e, m, lag, axis):
    """sum of e(p) e(p + lag) and the pair count, over pairs where both pixels are in the mask m (all float tensors (1,1,H,W))."""
    if axis == "x":
        a, b, ma, mb = e[..., :, :-lag], e[..., :, lag:], m[..., :, :-lag], m[..., :, lag:]
    else:
        a, b, ma, mb = e[..., :-lag, :], e[..., lag:, :], m[..., :-lag, :], m[..., lag:, :]
    w = ma * mb
    return (a * b * w).sum().item(), w.sum().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True)
    p.add_argument("--high_dir", required=True)
    p.add_argument("--size", type=int, default=0, help="0 = native resolution")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    g = torch.Generator().manual_seed(a.seed)
    lags = (1, 2, 3)
    acc = {k: {l: [0.0, 0.0] for l in lags} for k in ("obs", "ctl")}     # sum of products and pair count, both directions together
    var = {k: [0.0, 0.0] for k in acc}
    flat_share, cnt = [], 0
    for batch in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
        L0 = max_rgb(batch["low"])
        sig = immerkaer_sigma(L0).item()
        e = L0 - gaussian_blur(L0, 2.0)
        Ls = gaussian_blur(L0, 2.0)                                            # the noise is mostly gone here; a large gradient of Ls means real structure
        gx = (Ls[..., :, 1:] - Ls[..., :, :-1]).abs()
        gy = (Ls[..., 1:, :] - Ls[..., :-1, :]).abs()
        gmax = torch.zeros_like(L0)
        gmax[..., :, :-1] = torch.maximum(gmax[..., :, :-1], gx)
        gmax[..., :-1, :] = torch.maximum(gmax[..., :-1, :], gy)
        flat = (Fn.max_pool2d(gmax, 5, 1, 2) < 0.5 * sig).float()             # no structure in the 5x5 window around the pixel
        flat_share.append(flat.mean().item())
        ctl = torch.randn(L0.shape, generator=g) * sig
        ctl = ctl - gaussian_blur(ctl, 2.0)
        for k, field in (("obs", e), ("ctl", ctl)):
            var[k][0] += (field * field * flat).sum().item()
            var[k][1] += flat.sum().item()
            for l in lags:
                for ax in ("x", "y"):
                    s, c = _acorr_sums(field, flat, l, ax)
                    acc[k][l][0] += s
                    acc[k][l][1] += c
        cnt += 1
        if cnt >= a.n:
            break
    print(f"{cnt} images, size {a.size or 'native'}; flat pixels: {sum(flat_share) / len(flat_share) * 100:.1f} % on average")
    if acc["obs"][1][1] < 2000:
        print("TOO FEW flat pixels: the numbers below are not usable (the images have no flat places at this noise level).")
    for l in lags:
        r = {k: (acc[k][l][0] / max(acc[k][l][1], 1.0)) / max(var[k][0] / max(var[k][1], 1.0), 1e-12) for k in acc}
        print(f"lag {l}: autocorrelation of the noise proxy   observed {r['obs']:+.3f}   control (white noise, same filter) {r['ctl']:+.3f}")


if __name__ == "__main__":
    main()
