"""Measurement only, reference-free (low images only): does a model satisfy the Loss-7 consistency by ignoring the input (clipping / compressing) instead of removing noise?
Per checkpoint, over the images of --low_dir (native size unless --size), with the noisy copy I' made as in training (add_consist_noise, own sigma_hat, fixed seed):
  clipped %          pixels where any channel of R (before the output steps) is >= 0.999;  same for R_start (the formula)
  |R - R_start|      how much the network changes the start state (mean absolute)
  noise passthrough  mean |R_start(I') - R_start(I)|   (what the formula alone lets through)
  network noise      mean |R(I') - R(I)|                (what Loss 7 minimises)  and its ratio to the passthrough (< 1 = noise is reduced)
  luma std of R      global contrast of R and of R_start; mean luma of R and R_start
A model that 'cheats' shows many more clipped pixels, a lower global contrast and a network noise far below the passthrough with a large |R - R_start|.
  python -m phase6.diag_consist_check --checkpoints <runA>/last.pth <runB>/last.pth --names baseline L7 --low_dir .../eval15/low"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from . import _BASE  # noqa: F401
from .config import Phase6Config
from .model import Phase6Net, luma_bt601
from .prep import add_consist_noise

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load(path, size):
    im = Image.open(path).convert("RGB")
    if size:
        im = im.resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--names", nargs="+", default=None)
    p.add_argument("--low_dir", required=True)
    p.add_argument("--size", type=int, default=0)
    p.add_argument("--noise", default="signal", choices=["signal", "gauss"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    names = a.names or [os.path.basename(os.path.dirname(c)) for c in a.checkpoints]
    files = sorted(f for f in os.listdir(a.low_dir) if f.lower().endswith(EXT))
    dev = torch.device(a.device)
    print(f"{len(files)} images of {a.low_dir}; noise '{a.noise}' at each image's own sigma_hat (fixed seed); R = network output before the output steps")
    print(f"{'model':16s} {'clipped% R':>10s} {'clipped% Rs':>11s} {'|R-Rs|':>8s} {'passthru':>9s} {'net noise':>10s} {'ratio':>6s} {'std Y R':>8s} {'std Y Rs':>9s} {'mean Y R':>9s} {'mean Y Rs':>10s}")
    for ck, name in zip(a.checkpoints, names):
        cfg = Phase6Config(**json.load(open(os.path.join(os.path.dirname(ck), "config.json")))["phase6"])
        model = Phase6Net(cfg).to(dev)
        model.load_state_dict(torch.load(ck, map_location=dev)["model"])
        model.eval()
        g = torch.Generator().manual_seed(0)
        rows = []
        with torch.no_grad():
            for f in files:
                x = load(os.path.join(a.low_dir, f), a.size).to(dev)
                o = model(x)
                xn = add_consist_noise(x, o["sigma"], a.noise, g)
                on = model(xn)
                R, Rs = o["R"].clamp(0, 1), o["R_start"].clamp(0, 1)
                rows.append([(R.amax(1) >= 0.999).float().mean().item() * 100, (Rs.amax(1) >= 0.999).float().mean().item() * 100,
                             (R - Rs).abs().mean().item(), (on["R_start"].clamp(0, 1) - Rs).abs().mean().item(), (on["R"].clamp(0, 1) - R).abs().mean().item(),
                             luma_bt601(R).std().item(), luma_bt601(Rs).std().item(), luma_bt601(R).mean().item(), luma_bt601(Rs).mean().item()])
        m = np.mean(rows, axis=0)
        print(f"{name:16s} {m[0]:10.2f} {m[1]:11.2f} {m[2]:8.4f} {m[3]:9.4f} {m[4]:10.4f} {m[4] / m[3]:6.2f} {m[5]:8.4f} {m[6]:9.4f} {m[7]:9.4f} {m[8]:10.4f}")


if __name__ == "__main__":
    main()
