"""Scores three versions on paired sets (PSNR, SSIM) and unpaired sets (NIQE, PI, BRISQUE, LOE), all from the same weights and code.

  baseline = no cleaning, old target      new = wavelet cleaning, stable target      rdm = RDM denoiser, stable target

  python -m rdm_phase.evaluate --rdm_dir <dir> --out_dir <dir> --paired v1=<low>,<high> ... --unpaired DICM=<dir> ...

Unpaired metrics need pyiqa. A set whose folder is not found is skipped with a message."""
import argparse
import os
import shutil

import torch

from .inference import DEFAULT_CKPT, build, run_folder

ARMS = {"baseline": ("none", "old"), "new": ("wavelet", "stable"), "rdm": ("rdm", "stable")}
EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def image_dir(path: str) -> str:
    """path itself if it holds images, else its only sub-folder that does."""
    found = [root for root, _, files in os.walk(path) if any(f.lower().endswith(EXT) for f in files)]
    if path in found:
        return path
    if len(found) != 1:
        raise FileNotFoundError(f"cannot choose an image folder under {path}: {found}")
    return found[0]


def main():
    p = argparse.ArgumentParser(description="Compare baseline, new and rdm")
    p.add_argument("--rdm_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--paired", nargs="*", default=[], help="name=low_dir,high_dir")
    p.add_argument("--unpaired", nargs="*", default=[], help="name=dir")
    p.add_argument("--keep_format", action="store_true",
                   help="unpaired sets: save in the input's own format, as the S2UNet authors' test.py does (jpg -> JPEG)")
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    arms = {k: build(c, t, a.checkpoint, a.rdm_dir, device) for k, (c, t) in ARMS.items()}
    lines = []

    def report(line):
        print(line, flush=True)
        lines.append(line)

    def output(arm, name):
        d = os.path.join(a.out_dir, arm, name)
        shutil.rmtree(d, ignore_errors=True)          # only our own output folder: old files would be scored again
        return d

    for spec in a.paired:
        name, dirs = spec.split("=", 1)
        low, high = dirs.split(",")
        if not (os.path.isdir(low) and os.path.isdir(high)):
            report(f"SKIPPED {name}: folder not found")
            continue
        for arm, enhance in arms.items():
            n, psnr, ssim = run_folder(enhance, low, output(arm, name), device, high)
            report(f"{name:6s} {arm:9s} PSNR {psnr:.4f}  SSIM {ssim:.4f}  ({n} images)")

    if a.unpaired:
        from fixing_model_phase.metrics_noref import score_folder
    for spec in a.unpaired:
        name, path = spec.split("=", 1)
        if not os.path.isdir(path):
            report(f"SKIPPED {name}: folder not found")
            continue
        src = image_dir(path)
        types = sorted({os.path.splitext(f)[1].lower() for f in os.listdir(src) if f.lower().endswith(EXT)})
        report(f"{name}: input types {types}, outputs saved as " + ("the same type" if a.keep_format else "png"))
        for arm, enhance in arms.items():
            out = output(arm, name)
            n, _, _ = run_folder(enhance, src, out, device, keep_format=a.keep_format)
            m = score_folder(out, src, device=a.device)
            report(f"{name:6s} {arm:9s} " + "  ".join(f"{k.upper()} {v:.3f}" for k, v in m.items()) + f"  ({n} images)")

    with open(os.path.join(a.out_dir, "results.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
