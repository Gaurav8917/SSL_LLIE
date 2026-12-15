"""Train Phase 6 (the pipeline agreed on 2026-12-13). Self-supervised: only the low-light image is used by the loss.
No synthetic noise is added anywhere. The reference images of the validation split are used only to show PSNR / SSIM.
best.pth is chosen by the label-free validation loss. The external test set is evaluated once, at the end.

  python -m hidden_markov_rule_version.train --train_dir .../our485/low --train_high_dir .../our485/high --out_dir runs/p6 --epochs 30
Training settings (epochs, batch, lr, weight decay, patch size) are [interim]: they were not decided in the design talk.
"""
import argparse
import copy
import json
import os
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import _BASE  # noqa: F401
from s2unet.dataset import PairedTestDataset  # noqa: E402
from s2unet.utils import AverageMeter, count_parameters, psnr, save_checkpoint, set_seed, ssim  # noqa: E402

from phase5.data import NamedLowDataset, NamedPairDataset, make_split, save_split
from .data import NativeDataset
from .balance import set_w4, set_w5, set_w6, set_w7
from .config import Phase6Config
from .losses import total_loss
from .model import Phase6Net, forward_for_loss


def parse_args():
    p = argparse.ArgumentParser(description="Phase 6")
    p.add_argument("--train_dir", required=True)
    p.add_argument("--train_high_dir", default=None)
    p.add_argument("--val_count", type=int, default=50)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--test_low_dir", default=None)
    p.add_argument("--test_high_dir", default=None)
    p.add_argument("--test_size", type=int, default=256)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--lr_schedule", choices=["none", "cosine"], default="none",
                   help="none = constant lr (default, as in all earlier runs); cosine = lr falls from --lr to --lr_min over all epochs, stepped once per epoch")
    p.add_argument("--lr_min", type=float, default=0.0, help="final lr of the cosine schedule")
    p.add_argument("--patch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--show_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--show_image", default=None)
    p.add_argument("--show_low_dir", default=None, help="folder of the panel image (e.g. eval15/low); needs --show_high_dir and --show_image. Only for LOOKING at one image: "
                                                       "nothing is selected or tuned from it")
    p.add_argument("--show_high_dir", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--crop_mode", choices=["resize", "random_crop"], default="resize",
                   help="resize: whole image resized to patch_size x patch_size (base-code behaviour, as in Phase 5). "
                        "random_crop: native resolution, random patch_size crops for training, whole images for validation")
    p.add_argument("--grad_clip", type=float, default=0.0, help="max gradient norm; 0 = off (diagnostic switch)")
    p.add_argument("--calibrate_only", action="store_true", help="only calculate w4 (decision 8b), print the report and stop")
    d = Phase6Config()
    for name, val in d.to_dict().items():
        t = type(val) if val is not None else float
        if isinstance(val, bool):
            p.add_argument(f"--{name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=val)
        else:
            p.add_argument(f"--{name}", type=t, default=val)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    m = {k: AverageMeter() for k in ("psnr_rgb", "ssim_rgb", "psnr_y", "ssim_y")}
    for batch in loader:
        low, high = batch["low"].to(device), batch["high"].to(device)
        enh = model.enhance(low)
        for i in range(low.shape[0]):
            m["psnr_rgb"].update(psnr(enh[i], high[i], "rgb"))
            m["ssim_rgb"].update(ssim(enh[i], high[i], "rgb"))
            m["psnr_y"].update(psnr(enh[i], high[i], "y"))
            m["ssim_y"].update(ssim(enh[i], high[i], "y"))
    model.train()
    return {k: v.avg for k, v in m.items()}


@torch.no_grad()
def validation_loss(model, dataset, cfg, device):
    """Label-free: the same four-term loss on the validation images (no noise is added, so it is deterministic)."""
    was = model.training
    model.eval()
    meter = AverageMeter()
    for i in range(len(dataset)):
        low = dataset[i]["low"].unsqueeze(0).to(device)
        meter.update(total_loss(forward_for_loss(model, low, torch.Generator().manual_seed(0)), low, cfg)["L_total"].item())
    model.train(was)
    return meter.avg


@torch.no_grad()
def show_panel(models, dataset, name, out_dir, epoch, device):
    """Rows = [(label, model)]; columns: input | R (the enhanced image) | L | start state R_start | reference."""
    from PIL import Image
    item = dataset[dataset.names.index(name)]
    low = item["low"].unsqueeze(0).to(device)
    rows = []
    for _, m in models:
        was = m.training
        m.eval()
        o = m(low)
        m.train(was)
        cols = [low, o["R"].clamp(0, 1), o["L"].clamp(0, 1).repeat(1, 3, 1, 1), o["R_start"]]
        if "high" in item:
            cols.append(item["high"].unsqueeze(0).to(device))
        rows.append(torch.cat([c[0] for c in cols], dim=2))
    arr = (torch.cat(rows, dim=1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    os.makedirs(os.path.join(out_dir, "panels"), exist_ok=True)
    img = Image.fromarray(arr)
    img.save(os.path.join(out_dir, "panels", f"epoch_{epoch:03d}.png"))
    print(f"[show] {name}: epoch {epoch}. Columns: input | R (enhanced output) | L | R_start (before the network)"
          + (" | reference" if "high" in item else ""))
    for i, (label, mdl) in enumerate(models):
        line = f"       row {i + 1}: {label}"
        if "high" in item:                                   # numbers of THIS image only (model.enhance, i.e. with the output steps of the config)
            was = mdl.training
            mdl.eval()
            enh = mdl.enhance(low)[0]
            mdl.train(was)
            hi = item["high"].to(device)
            line += "  |  this image: PSNR(RGB) {:.3f} SSIM(RGB) {:.4f}  PSNR(Y) {:.3f} SSIM(Y) {:.4f}".format(
                psnr(enh, hi, "rgb"), ssim(enh, hi, "rgb"), psnr(enh, hi, "y"), ssim(enh, hi, "y"))
        print(line)
    try:
        from IPython.display import display
        display(img)
    except ImportError:
        pass


def main():
    args = parse_args()
    cfg = Phase6Config(**{k: getattr(args, k) for k in Phase6Config().to_dict()})
    set_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    train_names, val_names = make_split(args.train_dir, args.val_count, args.split_seed)
    save_split(os.path.join(args.out_dir, "split.json"), train_names, val_names, args.split_seed)
    native = args.crop_mode == "random_crop"
    if native:
        train_set = NativeDataset(args.train_dir, train_names, patch=args.patch_size, random_crop=True)
        calib_set = NativeDataset(args.train_dir, train_names, patch=args.patch_size, random_crop=False)
    else:
        train_set = calib_set = NamedLowDataset(args.train_dir, train_names, args.patch_size)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=(device.type == "cuda"), drop_last=False)
    val_set = val_loader = None
    if val_names and args.train_high_dir:
        val_set = (NativeDataset(args.train_dir, val_names, args.train_high_dir) if native
                   else NamedPairDataset(args.train_dir, args.train_high_dir, val_names, args.patch_size))
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)
    elif val_names:
        val_set = (NativeDataset(args.train_dir, val_names) if native else NamedLowDataset(args.train_dir, val_names, args.patch_size))
        print("NOTE: no --train_high_dir, so no PSNR is shown. best.pth is still chosen label-free.")
    show_name = args.show_image or (val_names[0] if val_names else (train_names[0] if train_names else None))
    show_set = val_set
    if args.show_low_dir or args.show_high_dir:                          # the panel image comes from another folder (e.g. one image of eval15)
        if not (args.show_low_dir and args.show_high_dir and args.show_image):
            raise ValueError("--show_low_dir, --show_high_dir and --show_image must be given together")
        show_set = (NativeDataset(args.show_low_dir, [show_name], args.show_high_dir) if native
                    else NamedPairDataset(args.show_low_dir, args.show_high_dir, [show_name], args.patch_size))
        print(f"NOTE: the panel shows {show_name} from {args.show_low_dir} (display only; no number or choice is taken from it).")
    if show_set is None and show_name and args.train_high_dir:          # no validation split (val_count 0): the panel shows a TRAINING image, with its reference
        show_set = (NativeDataset(args.train_dir, [show_name], args.train_high_dir) if native
                    else NamedPairDataset(args.train_dir, args.train_high_dir, [show_name], args.patch_size))
        print(f"NOTE: no validation split, so the panel shows the training image {show_name} (not an unseen image).")

    if cfg.w4 is None or (cfg.edge_keep and cfg.w5 is None) or (cfg.bright_keep and cfg.w6 is None) or (cfg.consist and cfg.w7 is None):
        n = min(cfg.balance_images, len(train_set))
        imgs = torch.stack([calib_set[i]["low"] for i in range(n)]).to(device)
        if cfg.w4 is None:                                # decision 8b: from the exact start state of training images, then fixed
            print(f"Calculating w4 (decision 8b) from {n} training images ...")
            set_w4(imgs, cfg)
        if cfg.edge_keep and cfg.w5 is None:              # Loss 5: from the blurred start state, relative to w4, then fixed
            print(f"Calculating w5 (Loss 5) from {n} training images ...")
            set_w5(imgs, cfg)
        if cfg.bright_keep and cfg.w6 is None:            # Loss 6: from the start state shifted by +0.05, relative to w4, then fixed
            print(f"Calculating w6 (Loss 6) from {n} training images ...")
            set_w6(imgs, cfg)
        if cfg.consist and cfg.w7 is None:                # Loss 7: from the start state of the noisy input, relative to w4, then fixed
            print(f"Calculating w7 (Loss 7) from {n} training images ...")
            set_w7(imgs, cfg)
    if args.calibrate_only:
        return
    model = Phase6Net(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr_min)
                 if args.lr_schedule == "cosine" else None)
    print(f"Data: crop_mode={args.crop_mode} (" + ("native resolution, random %dx%d crops, whole validation images)" % (args.patch_size, args.patch_size)
          if native else "images resized to %dx%d)" % (args.patch_size, args.patch_size)))
    print(f"Device {device} | training images {len(train_set)} (validation split {len(val_names)}) | params {count_parameters(model):,}")
    print("Start: sigma_r = %.1f x sigma_hat (Immerkaer on max-RGB) | bilateral radius %d sigma_s %.1f | eps_div %.0e"
          % (cfg.sigma_k, cfg.bil_radius, cfg.bil_sigma_s, cfg.eps_div))
    print(f"Switches: rec_loss={cfg.rec_loss} (eps {cfg.charb_eps}) | rec_tol={cfg.rec_tol} | out_bound={cfg.out_bound} | grad_clip={args.grad_clip}  (defaults = the agreed design)")
    print(f"Loss weights (fixed): w1={cfg.w1} w2={cfg.w2} w3={cfg.w3} (theta {cfg.theta}, detach {cfg.detach_w3}) w4={cfg.w4:.4f}" + (f" w5={cfg.w5:.4f} (edge keeping on)" if cfg.edge_keep else "") + (f" w6={cfg.w6:.4f} (brightness keeping on)" if cfg.bright_keep else "") + (f" w7={cfg.w7:.4f} (noise consistency on, {cfg.consist_noise} noise)" if cfg.consist else ""))
    with open(os.path.join(args.out_dir, "config.json"), "w") as fh:
        json.dump({"phase6": cfg.to_dict(), "args": vars(args)}, fh, indent=2)
    log_path = os.path.join(args.out_dir, "train_log.txt")
    if os.path.exists(log_path):
        os.replace(log_path, log_path.replace(".txt", f".old_{int(time.time())}.txt"))

    monitor = None
    if args.test_low_dir and args.test_high_dir:                          # watch the test set (e.g. eval15) every show_every epochs; nothing is chosen from it
        monitor = DataLoader(PairedTestDataset(args.test_low_dir, args.test_high_dir, size=args.test_size or None), batch_size=1)
    best_val, best_psnr, best_epoch, best_model, wrote_best = float("inf"), -1.0, 0, None, False
    prev_lt = float("inf")
    for epoch in range(args.epochs):
        t0, meters = time.time(), {}
        for batch in tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}", leave=False):
            low = batch["low"].to(device, non_blocking=True)
            terms = total_loss(forward_for_loss(model, low), low, cfg)
            optimizer.zero_grad(set_to_none=True)
            terms["L_total"].backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            for k, v in terms.items():
                meters.setdefault(k, AverageMeter()).update(v.item(), low.shape[0])
        line = f"epoch {epoch + 1:3d}/{args.epochs}  " + " ".join(f"{k}={m.avg:.4f}" for k, m in meters.items()) + f"  ({time.time() - t0:.1f}s)"
        vl, m, better = None, None, False
        if val_set is not None:
            vl = validation_loss(model, val_set, cfg, device)
            line += f"  |  val_loss={vl:.4f}"
            better = vl < best_val
            best_val = min(best_val, vl)
        if val_loader is not None:
            m = evaluate(model, val_loader, device)
            best_psnr = max(best_psnr, m["psnr_rgb"])
            line += "  |  PSNR(RGB) {psnr_rgb:.3f} SSIM(RGB) {ssim_rgb:.4f}  PSNR(Y) {psnr_y:.3f} SSIM(Y) {ssim_y:.4f}".format(**m)
        if monitor is not None:                                           # test-set numbers on the epoch line (display only; nothing is chosen from them)
            mt = evaluate(model, monitor, device)
            line += "  |  TEST({}) PSNR(RGB) {psnr_rgb:.3f} SSIM(RGB) {ssim_rgb:.4f}  PSNR(Y) {psnr_y:.3f} SSIM(Y) {ssim_y:.4f}".format(
                "native" if not args.test_size else args.test_size, **mt)
        if better:
            save_checkpoint(os.path.join(args.out_dir, "best.pth"), model, optimizer, epoch + 1,
                            {"val_loss": vl, "metrics": m, "selected_on": "label-free validation loss"})
            wrote_best, best_epoch = True, epoch + 1
            if show_name:
                best_model = copy.deepcopy(model).eval()
            line += "   <- best (validation loss)"
        if scheduler is not None:
            line += f"  lr={optimizer.param_groups[0]['lr']:.2e}"       # lr used in THIS epoch
            scheduler.step()
        lt = meters["L_total"].avg
        if epoch > 0 and lt > 2.0 * prev_lt:                              # display-only warning, nothing is changed or chosen by it
            line += f"   <-- WARNING: L_total jumped x{lt / prev_lt:.1f} (training may be unstable)"
        prev_lt = lt
        print(line)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")
        save_checkpoint(os.path.join(args.out_dir, "last.pth"), model, optimizer, epoch + 1, {"best_val_loss": best_val})
        if show_name and show_set is not None and (epoch + 1) % args.show_every == 0:
            rows = [(f"current model (epoch {epoch + 1})", model)]
            if best_model is not None:
                rows.append((f"best-so-far by validation loss (epoch {best_epoch})", best_model))
            show_panel(rows, show_set, show_name, args.out_dir, epoch + 1, device)
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(os.path.join(args.out_dir, f"epoch_{epoch + 1:03d}.pth"), model, optimizer, epoch + 1)

    if args.test_low_dir and args.test_high_dir:
        test = DataLoader(PairedTestDataset(args.test_low_dir, args.test_high_dir, size=args.test_size or None), batch_size=1)
        res = {"last": evaluate(model, test, device)}
        bp = os.path.join(args.out_dir, "best.pth")
        if wrote_best and os.path.exists(bp):
            model.load_state_dict(torch.load(bp, map_location=device)["model"])
            res["best_on_validation"] = evaluate(model, test, device)
        print("FINAL TEST (after training, nothing chosen from it):", json.dumps(res))
        with open(os.path.join(args.out_dir, "test_results.json"), "w") as fh:
            json.dump(res, fh, indent=1)
    print("Training finished. Checkpoints in", args.out_dir)


if __name__ == "__main__":
    main()
