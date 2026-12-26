"""Stage 3 and 4: set c, w4, w5 once, then train the U-Net (RDM frozen). eval15 references are used only to show scores
and to keep best_eval15.pth.
  python -m rtv_phase.train --lol_dir <LOL> --rdm_dir <train_rdm out> --out_dir <out>"""
import argparse                                                # command line
import json                                                    # save settings
import os                                                      # paths
import shutil                                                  # copy the RDM weights
import time                                                    # timing

import numpy as np                                             # averages
import torch                                                   # tensors

from run1_phase.data import load_image, resize_bicubic         # image reading and resizing
from run1_phase.monitor import score, to_uint8                 # authors' PSNR / SSIM

from .anchor import loss_total                                 # five losses with a selectable loss 2
from .common import clean_image, decompose_folder              # RTV and RDM steps
from .config import Config                                     # settings
from .model import RtvNet                                      # start state + U-Net
from .rdm import ReflectanceRDM                                # trained denoiser
from .start import set_c, set_weights                          # one-time constants


def main():   # command-line entry
    p = argparse.ArgumentParser(description="Train the U-Net of rtv_phase")        # options
    p.add_argument("--lol_dir", required=True)                                     # dataset root
    p.add_argument("--rdm_dir", required=True)                                     # output of train_rdm
    p.add_argument("--out_dir", required=True)                                     # where to save
    p.add_argument("--epochs", type=int, default=120)                              # baseline value
    p.add_argument("--batch_size", type=int, default=16)                           # baseline value
    p.add_argument("--lr", type=float, default=3e-3)                               # baseline value
    p.add_argument("--weight_decay", type=float, default=0.01)                     # baseline value
    p.add_argument("--patch_size", type=int, default=256)                          # training size
    p.add_argument("--target", choices=("stable", "old"), default="stable")        # brightness formula
    p.add_argument("--anchor", choices=("pixel", "none", "patch"), default="pixel")   # loss 2 choice
    p.add_argument("--anchor_patch", type=int, default=8)                          # patch size for "patch"
    p.add_argument("--seed", type=int, default=0)                                  # repeatable run
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")   # GPU if present
    a = p.parse_args()                                                             # read options
    torch.manual_seed(a.seed)                                                      # fix randomness
    device, cfg = torch.device(a.device), Config(target=a.target, anchor=a.anchor, anchor_patch=a.anchor_patch)   # device and settings
    os.makedirs(a.out_dir, exist_ok=True)                                          # output folder

    rdm = ReflectanceRDM(cfg.r_max).to(device).eval()                              # denoiser, frozen
    rdm.load_state_dict(torch.load(os.path.join(a.rdm_dir, "rdm.pth"), map_location=device, weights_only=True)["model"])   # load saved weights
    shutil.copy(os.path.join(a.rdm_dir, "rdm.pth"), os.path.join(a.out_dir, "rdm.pth"))   # run folder is complete

    cache = torch.load(os.path.join(a.rdm_dir, "train_L.pt"), map_location="cpu", weights_only=True)   # saved L maps
    low_dir = os.path.join(a.lol_dir, "our485", "low")                             # dark training images only
    pairs = []                                                                     # (J, L) at native size
    for i, n in enumerate(cache["names"]):                                         # each training image
        image = load_image(os.path.join(low_dir, n)).unsqueeze(0).to(device)       # dark image
        L = cache["L"][i:i + 1].to(device).float()                                 # its illumination
        pairs.append((clean_image(rdm, image, L, cfg), L))                         # clean dark image and L
    c = set_c(pairs, cfg)                                                          # brightness constant
    print(f"target={cfg.target}  c={c:.4f}", flush=True)                           # show

    small = []                                                                     # resized training set
    for J, L in pairs:                                                             # each image
        small.append((resize_bicubic(J[0].cpu(), a.patch_size), resize_bicubic(L[0].cpu(), a.patch_size).clamp_min(cfg.l_floor)))
    J_all = torch.stack([s[0] for s in small])                                     # all clean images
    L_all = torch.stack([s[1] for s in small])                                     # all illuminations
    first = [(J_all[i:i + 1].to(device), L_all[i:i + 1].to(device)) for i in range(min(cfg.balance_images, len(small)))]
    w4, w5 = set_weights(first, cfg)                                               # loss weights 4 and 5
    print(f"w4={w4:.4f}  w5={w5:.4f}  anchor={cfg.anchor}", flush=True)             # show

    model = RtvNet(cfg).to(device)                                                 # new U-Net
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)     # optimiser
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=0.0)  # slowly lower the rate
    json.dump({"rtv_phase": cfg.to_dict(), "args": vars(a)}, open(os.path.join(a.out_dir, "config.json"), "w"), indent=2)   # save the settings

    test = os.path.join(a.lol_dir, "eval15")                                       # test pairs (scores only)
    names, images, lights = decompose_folder(os.path.join(test, "low"), cfg, device)     # RTV once
    tests = []                                                                     # prepared test set
    for n, image, L in zip(names, images, lights):                                 # each test image
        L = L.to(device).float()                                                   # illumination
        J = clean_image(rdm, image.to(device).float() / 255.0, L, cfg)             # clean dark image
        tests.append((J, L, load_image(os.path.join(test, "high", n)).unsqueeze(0).to(device)))   # reference for score

    best = -1.0                                                                    # best PSNR so far
    log = open(os.path.join(a.out_dir, "train_log.txt"), "w")                      # log file
    for epoch in range(1, a.epochs + 1):                                           # training passes
        t0, total = time.time(), 0.0                                               # clock and loss sum
        model.train()                                                              # training mode
        for idx in torch.randperm(len(small)).split(a.batch_size):                 # shuffled batches
            J, L = J_all[idx].to(device), L_all[idx].to(device)                    # one batch
            loss = loss_total(model(J, L), J, cfg)                                 # losses use dark data only
            opt.zero_grad(set_to_none=True)                                        # clear gradients
            loss.backward()                                                        # compute gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)                # limit step size
            opt.step()                                                             # update U-Net
            total += loss.item() * len(idx)                            # collect loss
        sched.step()                                                               # next learning rate
        model.eval()                                                               # test mode
        scores = [score(to_uint8(model.enhance(J, L)), gt, device) for J, L, gt in tests]   # eval15 scores
        psnr, ssim = np.mean(scores, axis=0)                                       # averages
        line = f"epoch {epoch:3d}/{a.epochs}  loss {total / len(small):.5f}  eval15 PSNR {psnr:.4f} SSIM {ssim:.4f}  ({time.time() - t0:.0f} s)"
        state = {"model": model.state_dict(), "epoch": epoch}                      # weights to save
        torch.save(state, os.path.join(a.out_dir, "last.pth"))                     # final epoch
        if psnr > best:                                                            # better than before
            best = psnr                                                            # remember
            torch.save(state, os.path.join(a.out_dir, "best_eval15.pth"))          # chosen with references (optimistic)
            line += "  <- best"                                                    # mark it
        print(line, flush=True)                                                    # show
        log.write(line + "\n")                                                     # store
        log.flush()                                                                # write now


if __name__ == "__main__":   # run as a script
    main()   # start
