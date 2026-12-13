"""Diagnostic (the reference columns use the reference; nothing is chosen from it): is the per-image brightness (achromatic offset) the main error,
and does the network shift it? Mean BT.601 luma of: input, R_start (formula), R (trained model), reference, per image;
and the mean luma shift of the network (R - R_start) in dark / middle / bright pixels, split by the input's L0 (terciles over all images; reference-free).
  python -m phase6.diag_exposure --checkpoint <run>/last.pth --low_dir .../eval15/low --high_dir .../eval15/high [--size 0]"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402

from .config import Phase6Config
from .model import Phase6Net, luma_bt601
from .prep import build_start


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
    rows, store = [], []
    with torch.no_grad():
        for batch in DataLoader(PairedTestDataset(a.low_dir, a.high_dir, size=a.size or None), batch_size=1):
            low, high = batch["low"].to(dev), batch["high"].to(dev)
            st = build_start(low, cfg)
            R = model.enhance(low).clamp(0, 1)
            Rs = st["R_start"].clamp(0, 1)
            Ys, Y, Yr = luma_bt601(Rs), luma_bt601(R), luma_bt601(high)
            rows.append((batch["name"][0], luma_bt601(low).mean().item(), Ys.mean().item(), Y.mean().item(), Yr.mean().item()))
            store.append((st["L0"].flatten().cpu(), (Y - Ys).flatten().cpu()))
    print(f"{'image':10s} {'input':>7s} {'R_start':>8s} {'R':>7s} {'reference':>10s}   {'R-ref':>7s} {'R_start-ref':>12s}")
    for n, i, s, r, f in rows:
        print(f"{n:10s} {i:7.3f} {s:8.3f} {r:7.3f} {f:10.3f}   {r - f:+7.3f} {s - f:+12.3f}")
    m = lambda j: sum(r[j] for r in rows) / len(rows)
    d_r = [r[3] - r[4] for r in rows]
    d_s = [r[2] - r[4] for r in rows]
    print(f"mean:      {m(1):7.3f} {m(2):8.3f} {m(3):7.3f} {m(4):10.3f}   {sum(d_r) / len(d_r):+7.3f} {sum(d_s) / len(d_s):+12.3f}")
    print(f"mean |error of the image mean|:  R {sum(abs(x) for x in d_r) / len(d_r):.3f} | R_start {sum(abs(x) for x in d_s) / len(d_s):.3f}   "
          f"images brighter than the reference:  R {sum(x > 0 for x in d_r)}/{len(d_r)} | R_start {sum(x > 0 for x in d_s)}/{len(d_s)}")
    L0 = torch.cat([s[0] for s in store]); dY = torch.cat([s[1] for s in store])
    q = torch.quantile(L0[:: max(1, len(L0) // 1_000_000)], torch.tensor([1 / 3, 2 / 3]))
    print("network luma shift (R - R_start) by the input's L0 (reference-free):")
    for name, mask in (("dark third", L0 < q[0]), ("middle third", (L0 >= q[0]) & (L0 < q[1])), ("bright third", L0 >= q[1])):
        print(f"  {name:13s} L0 < {q[0]:.3f}" if name == "dark third" else f"  {name:13s}", f"mean shift {dY[mask].mean():+.4f}")


if __name__ == "__main__":
    main()
