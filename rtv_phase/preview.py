"""Look at the new start image BEFORE training the networks (no denoiser yet, so it is noisy).
Columns: dark image x5 | current start (bilateral) | RTV illumination x5 | reflectance / 2 | new start.
  python -m rtv_phase.preview --lol_dir <LOL> --out preview.png"""
import argparse                                                # command line
import os                                                      # paths

import torch                                                   # tensors
from PIL import Image, ImageDraw                               # build the picture

from run1_phase.config import Config as OldConfig              # settings of the current start
from run1_phase.monitor import to_uint8                        # tensor to 8-bit
from run1_phase.prep import build_start as old_start           # current start state
from run1_phase.target import set_c as old_set_c, target_samples   # its constant c

from .common import decompose_folder                           # RTV on a folder
from .config import Config                                     # settings
from .rtv import reflectance                                   # R = I / L
from .start import build_start, set_c                          # new start state


def main():
    p = argparse.ArgumentParser(description="Preview the RTV start image")         # options
    p.add_argument("--lol_dir", required=True)                                     # dataset root
    p.add_argument("--out", default="preview.png")                                 # output picture
    p.add_argument("--images", nargs="*", default=["1.png", "23.png", "493.png", "778.png"])   # eval15 names
    p.add_argument("--c_images", type=int, default=32)                             # training images used for c
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")   # GPU if present
    a = p.parse_args()                                                             # read options
    device, cfg, old = torch.device(a.device), Config(), OldConfig()               # device and settings

    low = os.path.join(a.lol_dir, "our485", "low")                                 # training folder
    from run1_phase.data import list_names, load_image                             # image reading
    pairs, samples = [], []                                                        # data for the constants
    from .rtv import illumination                                                  # static RTV
    for n in list_names(low)[:a.c_images]:                                         # a few dark training images
        image = load_image(os.path.join(low, n)).unsqueeze(0).to(device)           # dark image
        pairs.append((image, illumination(image, cfg)))                            # for the new c
        r, m = target_samples(image, old)                                          # for the old c
        samples.append((r.cpu(), m))
    set_c(pairs, cfg)                                                              # preview value of new c
    old_set_c(samples, old)                                                        # preview value of current c

    rows = []                                                                      # picture rows
    for n in a.images:                                                             # chosen test images
        path = os.path.join(a.lol_dir, "eval15", "low", n)                         # dark test image
        if not os.path.exists(path):                                               # skip missing names
            continue
        image = load_image(path).unsqueeze(0).to(device)                           # I
        L = illumination(image, cfg)                                               # new illumination
        tiles = [(image * 5).clamp(0, 1),                                          # dark, shown brighter
                 old_start(image, old)["R_start"],                                 # current start
                 (L * 5).clamp(0, 1).repeat(1, 3, 1, 1),                           # RTV illumination, shown brighter
                 (reflectance(image, L, cfg) / 2).clamp(0, 1),                     # reflectance, halved
                 build_start(image, L, cfg)["R_start"]]                            # new start
        rows.append([Image.fromarray(to_uint8(t)) for t in tiles])                 # to pictures
    w, h = rows[0][0].size                                                         # tile size
    sheet = Image.new("RGB", (5 * w, len(rows) * h + 20), (255, 255, 255))         # blank page
    draw = ImageDraw.Draw(sheet)                                                   # for captions
    for x, name in enumerate(("dark x5", "current start", "RTV illumination x5", "reflectance / 2", "new start")):
        draw.text((x * w + 4, 4), name, fill=(0, 0, 0))                            # column title
    for y, row in enumerate(rows):                                                 # each image
        for x, tile in enumerate(row):                                             # each column
            sheet.paste(tile, (x * w, 20 + y * h))                                 # place it
    sheet.save(a.out)                                                              # write the picture
    print(f"saved {a.out}")                                                        # done


if __name__ == "__main__":
    main()
