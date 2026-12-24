"""Package a finished training run into a small, weights-only folder that can be committed to GitHub.

  python -m run1_phase.export_weights --run_dir <training out_dir> --dest run1_phase/weights/<name>

Copies best_eval15.pth and last.pth WITHOUT the optimiser state, plus config.json, train_log.txt and the 493.png progress panel."""
import argparse
import os
import shutil

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--dest", required=True)
    a = p.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    for name in ("best_eval15.pth", "last.pth"):
        src = os.path.join(a.run_dir, name)
        if os.path.exists(src):
            ck = torch.load(src, map_location="cpu", weights_only=True)
            keep = {k: v for k, v in ck.items() if k != "optimizer"}          # weights and small notes only
            torch.save(keep, os.path.join(a.dest, name))
            print(f"{name}: epoch {ck.get('epoch')} -> {os.path.getsize(os.path.join(a.dest, name)) / 1e6:.2f} MB")
    for name in ("config.json", "train_log.txt"):
        if os.path.exists(os.path.join(a.run_dir, name)):
            shutil.copy(os.path.join(a.run_dir, name), a.dest)
    panel = os.path.join(a.run_dir, "panels", "panel_progress.png")
    if os.path.exists(panel):
        shutil.copy(panel, a.dest)
    print("exported to", a.dest)


if __name__ == "__main__":
    main()
