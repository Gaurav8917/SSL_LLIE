"""Train Run 1 (self-supervised: only the 485 low-light LOL images are used by the loss).
Changes against fixing_model_phase: wavelet-cleaned input, exposure-stable target F, start learning rate 1e-3.

  python -m run1_phase.train --lol_dir <LOL root> --out_dir <output folder>

The LOL root holds our485/{low,high} and eval15/{low,high}. Only our485/low is used for training.
eval15 is used for DISPLAY (per-epoch numbers and the 493.png panel). The only thing chosen from it is best_eval15.pth (below); no constant or setting is.
Checkpoints: last.pth (final epoch, nothing selected) and best_eval15.pth (the epoch with the highest eval15 PSNR).
best_eval15.pth is SELECTED USING THE REFERENCE IMAGES of eval15, so its eval15 score is optimistic and must be disclosed as such.
No seed is set, so two runs differ slightly."""
import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .balance import set_w4, set_w5
from .config import Config
from .data import CleanedLowLightDataset
from .losses import total_loss
from .model import Phase6Net
from .monitor import Eval15, ProgressPanel
from .target import set_c


class AverageMeter:
    """Running mean."""
    def __init__(self):
        self.sum, self.count = 0.0, 0

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.sum / self.count if self.count else 0.0


def parse_args():
    p = argparse.ArgumentParser(description="Train Run 1: wavelet-cleaned input + exposure-stable target F")
    p.add_argument("--lol_dir", required=True, help="LOL root with our485/{low,high} and eval15/{low,high}")
    p.add_argument("--out_dir", required=True, help="folder for checkpoints, log, config and panels")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3, help="start learning rate (cosine schedule down to --lr_min)")
    p.add_argument("--lr_min", type=float, default=0.0)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0, help="max gradient norm")
    p.add_argument("--patch_size", type=int, default=256, help="training images are resized to patch_size x patch_size")
    p.add_argument("--num_workers", type=int, default=0, help="0 is enough: the images are already in memory")
    p.add_argument("--train_on_raw", action="store_true", help="diagnostic: train on the original dark images (no cleaning); testing still cleans")
    p.add_argument("--panel_image", default="493.png", help="eval15 image shown in the comparison panel")
    p.add_argument("--panel_every", type=int, default=10, help="add one panel tile every N epochs")
    p.add_argument("--save_every", type=int, default=10, help="also keep a checkpoint every N epochs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    cfg = Config()
    low_dir = os.path.join(args.lol_dir, "our485", "low")
    test_low, test_high = os.path.join(args.lol_dir, "eval15", "low"), os.path.join(args.lol_dir, "eval15", "high")
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- data: all training images, low-light only, cleaned once at native size (unless --train_on_raw), then resized ----
    train_set = CleanedLowLightDataset(low_dir, cfg, args.patch_size, device, clean_train=not args.train_on_raw)
    set_c(train_set.target_stats, cfg)                              # constant c of the target F, then fixed
    print("Training input: " + ("ORIGINAL dark images (no cleaning); testing still cleans" if args.train_on_raw else "cleaned images J"))
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=(device.type == "cuda"), drop_last=False)

    # ---- loss weights w4, w5: set once from the first balance_images training images, then fixed ----
    n = min(cfg.balance_images, len(train_set))
    imgs = torch.stack([train_set[i]["low"] for i in range(n)]).to(device)
    print(f"Setting w4 and w5 from {n} training images (no reference used) ...")
    set_w4(imgs, cfg)
    set_w5(imgs, cfg)

    # ---- model, optimiser, schedule ----
    model = Phase6Net(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr_min)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device {device} | training images {len(train_set)} | parameters {n_params:,} | epochs {args.epochs}")
    print(f"Weights: w1={cfg.w1} w2={cfg.w2} w3={cfg.w3} w4={cfg.w4:.4f} w5={cfg.w5:.4f} | target c={cfg.c_target:.4f} | lr={args.lr}")
    with open(os.path.join(args.out_dir, "config.json"), "w") as fh:     # "phase6" = the model settings (key kept from earlier runs)
        json.dump({"phase6": cfg.to_dict(), "args": vars(args)}, fh, indent=2)

    # ---- display-only monitoring on eval15 and the 493.png panel ----
    monitor = Eval15(test_low, test_high, device)
    panel = ProgressPanel(test_low, test_high, args.panel_image, args.out_dir, device)
    panel.start(model)
    log_path = os.path.join(args.out_dir, "train_log.txt")
    open(log_path, "w").close()

    prev_total = float("inf")
    best_psnr, best_epoch = -1.0, 0                                  # best epoch by eval15 PSNR (uses the reference)
    for epoch in range(1, args.epochs + 1):
        t0, meters = time.time(), {}
        for batch in tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            low = batch["low"].to(device, non_blocking=True)
            terms = total_loss(model(low), low, cfg)               # the loss uses the low-light training image only
            optimizer.zero_grad(set_to_none=True)
            terms["L_total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            for k, v in terms.items():
                meters.setdefault(k, AverageMeter()).update(v.item(), low.shape[0])
        # ---- log line: training losses, lr of THIS epoch, eval15 numbers (display only) ----
        line = f"epoch {epoch:3d}/{args.epochs}  " + " ".join(f"{k}={m.avg:.4f}" for k, m in meters.items())
        line += f"  ({time.time() - t0:.1f}s)  lr={optimizer.param_groups[0]['lr']:.2e}"
        p, s = monitor.mean_scores(model)
        line += f"  |  eval15 (authors' protocol, hold, display only) PSNR {p:.4f} SSIM {s:.4f}"
        if p > best_psnr:                                           # keep the epoch with the highest eval15 PSNR
            best_psnr, best_epoch = p, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "eval15_psnr": p, "eval15_ssim": s,
                        "selected_on": "eval15 PSNR (uses the reference)"}, os.path.join(args.out_dir, "best_eval15.pth"))
            line += "   <- best eval15 PSNR so far"
        total = meters["L_total"].avg
        if epoch > 1 and total > 2.0 * prev_total:                 # warning only; nothing is changed by it
            line += f"   <-- WARNING: L_total jumped x{total / prev_total:.1f}"
        prev_total = total
        scheduler.step()
        print(line)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch},
                   os.path.join(args.out_dir, "last.pth"))        # last.pth = the final epoch, nothing selected
        if epoch % args.save_every == 0:
            torch.save({"model": model.state_dict(), "epoch": epoch}, os.path.join(args.out_dir, f"epoch_{epoch:03d}.pth"))
        if epoch % args.panel_every == 0:
            pp, ps = panel.add_epoch(model, epoch)
            print(f"[panel] {args.panel_image} after epoch {epoch}: PSNR {pp:.3f} SSIM {ps:.4f} (this image only, display only)")
    print(f"Training finished. last.pth = final epoch. best_eval15.pth = epoch {best_epoch} (eval15 PSNR {best_psnr:.4f}; selected with the reference, optimistic).")


if __name__ == "__main__":
    main()
