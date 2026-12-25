"""Scores baseline, the current RDM version (optional) and rtv_phase on paired and unpaired sets.
  python -m rtv_phase.evaluate --run_dir <train out> --out_dir <dir> --paired v1=<low>,<high> --unpaired DICM=<dir> --keep_format"""
import argparse                                                        # command line
import json                                                            # read settings
import os                                                              # paths
import shutil                                                          # clear our own output folder

import torch                                                           # tensors

from rdm_phase.evaluate import image_dir                               # finds the image folder
from rdm_phase.inference import DEFAULT_CKPT, build, run_folder        # other versions and the image loop

from .common import clean_image                                        # RDM on reflectance
from .config import Config                                             # settings
from .model import RtvNet                                              # start state + U-Net
from .rdm import ReflectanceRDM                                        # denoiser
from .rtv import illumination                                          # static RTV


def load(run_dir, checkpoint, device):   # helper
    """Returns enhance(I) -> (final image, clean dark image)."""
    cfg = Config(**json.load(open(os.path.join(run_dir, "config.json")))["rtv_phase"])          # settings of the run
    rdm = ReflectanceRDM(cfg.r_max).to(device).eval()                                           # denoiser
    rdm.load_state_dict(torch.load(os.path.join(run_dir, "rdm.pth"), map_location=device, weights_only=True)["model"])   # load saved weights
    model = RtvNet(cfg).to(device).eval()                                                       # network
    model.load_state_dict(torch.load(os.path.join(run_dir, checkpoint), map_location=device, weights_only=True)["model"])   # load saved weights

    @torch.no_grad()
    def enhance(image):   # helper
        L = illumination(image, cfg)                                   # steps 1-2: RTV then max over RGB
        J = clean_image(rdm, image, L, cfg)                            # steps 3-4: divide, denoise reflectance
        return model.enhance(J, L), J                                  # steps 5-8: target, U-Net, brightness match

    return enhance   # result


def main():   # command-line entry
    p = argparse.ArgumentParser(description="Compare rtv_phase with earlier versions")     # options
    p.add_argument("--run_dir", required=True)                                             # output of train
    p.add_argument("--out_dir", required=True)                                             # results
    p.add_argument("--checkpoint", default="last.pth")                                     # final epoch, like the other versions
    p.add_argument("--rdm_dir", default=None)                                              # rdm_phase output, optional
    p.add_argument("--paired", nargs="*", default=[])                                      # name=low,high
    p.add_argument("--unpaired", nargs="*", default=[])                                    # name=folder
    p.add_argument("--keep_format", action="store_true")                                   # jpg in, jpg out
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")     # GPU if present
    a = p.parse_args()                                                                     # read options
    device = torch.device(a.device)                                                        # device
    arms = {"baseline": build("none", "old", DEFAULT_CKPT, None, device)}                  # first version
    if a.rdm_dir and os.path.exists(os.path.join(a.rdm_dir, "rdm.pth")):                   # current best, if present
        arms["rdm"] = build("rdm", "stable", DEFAULT_CKPT, a.rdm_dir, device)
    arms["rtv"] = load(a.run_dir, a.checkpoint, device)                                    # new version
    os.makedirs(a.out_dir, exist_ok=True)                                                  # output folder
    lines = []                                                                             # collected results

    def report(line):   # helper
        print(line, flush=True)                                        # show
        lines.append(line)                                             # store

    def fresh(arm, name):   # helper
        d = os.path.join(a.out_dir, arm, name)                         # our own output folder
        shutil.rmtree(d, ignore_errors=True)                           # remove old results
        return d   # result

    for spec in a.paired:                                              # sets with references
        name, dirs = spec.split("=", 1)                                # split name and folders
        low, high = dirs.split(",")                                    # dark and bright folders
        if not (os.path.isdir(low) and os.path.isdir(high)):           # folder missing
            report(f"SKIPPED {name}: folder not found")                # say so
            continue                                                   # next set
        for arm, enhance in arms.items():                              # each version
            n, psnr, ssim = run_folder(enhance, low, fresh(arm, name), device, high)
            report(f"{name:6s} {arm:9s} PSNR {psnr:.4f}  SSIM {ssim:.4f}  ({n} images)")   # one result line
    if a.unpaired:                                                     # sets without references
        from fixing_model_phase.metrics_noref import score_folder      # NIQE, PI, BRISQUE, LOE
    for spec in a.unpaired:                                            # each set
        name, path = spec.split("=", 1)                                # split name and folder
        if not os.path.isdir(path):                                    # folder missing
            report(f"SKIPPED {name}: folder not found")                # say so
            continue                                                   # next set
        src = image_dir(path)                                          # image folder
        for arm, enhance in arms.items():                              # each version
            out = fresh(arm, name)                                     # output folder
            n, _, _ = run_folder(enhance, src, out, device, keep_format=a.keep_format)
            m = score_folder(out, src, device=a.device)                # scores
            report(f"{name:6s} {arm:9s} " + "  ".join(f"{k.upper()} {v:.3f}" for k, v in m.items()) + f"  ({n} images)")   # one result line
    open(os.path.join(a.out_dir, "results.txt"), "w").write("\n".join(lines) + "\n")       # save table


if __name__ == "__main__":   # run as a script
    main()   # start
