"""
Training script.  Implements Algorithm 1 of the paper.

Paper, Sec. IV-A1:
    "The network parameters are initialized using the Kaiming normal method.
     The AdamW optimizer is used to update the network parameters with a fixed
     learning rate of 0.001, and default beta values (0.9, 0.999).  The network
     is trained for 120 epochs with a batch size of 16.  Considering the limited
     computational resource, all images are resized to 256x256 and no data
     augmentation strategy is used."

Training is fully self-supervised: only low-light images are read.  The
`--eval_*` arguments are optional and are used for monitoring only; they never
influence the gradients.

Example
-------
python train.py ^
    --train_dir data/LOL/our485/low ^
    --eval_low_dir data/LOL/eval15/low ^
    --eval_high_dir data/LOL/eval15/high ^
    --out_dir runs/s2unet
"""

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import get_config
from s2unet.dataset import LowLightTrainDataset, PairedTestDataset
from s2unet.losses import S2UNetLoss
from s2unet.model import S2UNet
from s2unet.utils import (AverageMeter, count_parameters, psnr,
                          save_checkpoint, set_seed, ssim)


def parse_args():
    cfg = get_config()
    p = argparse.ArgumentParser(description="Train S2UNet (Liu et al., TIP 2026)")
    p.add_argument("--train_dir", required=True,
                   help="folder with the 485 LOL low-light training images")
    p.add_argument("--eval_low_dir", default=None,
                   help="optional: low-light images for monitoring")
    p.add_argument("--eval_high_dir", default=None,
                   help="optional: matching normal-light references")
    p.add_argument("--out_dir", default="runs/s2unet")
    p.add_argument("--epochs", type=int, default=cfg.train.epochs)
    p.add_argument("--batch_size", type=int, default=cfg.train.batch_size)
    p.add_argument("--lr", type=float, default=cfg.train.lr)
    p.add_argument("--weight_decay", type=float, default=cfg.train.weight_decay)
    p.add_argument("--patch_size", type=int, default=cfg.train.patch_size)
    p.add_argument("--num_workers", type=int, default=cfg.train.num_workers)
    p.add_argument("--seed", type=int, default=cfg.train.seed)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--resume", default=None)
    # Loss-weight overrides.  Omitted -> the paper's value from config.py.
    # Passing them on the command line avoids editing config.py between runs,
    # which is easy to get wrong; whatever is used is recorded in config.json.
    p.add_argument("--no_gamma", action="store_true",
                   help="NULL CONTROL: auxiliary image = I_l (no gamma), so "
                        "the two branches differ only by their Poisson draw")
    p.add_argument("--gamma", type=float, default=None,
                   help=f"auxiliary gamma (Eq. 8); paper {cfg.degradation.gamma}")
    p.add_argument("--mu", type=float, default=None,
                   help=f"L_il weight (Eq. 13); paper {cfg.loss.mu}")
    p.add_argument("--lambda1", type=float, default=None,
                   help=f"max-entropy weight (Eq. 15); paper {cfg.loss.lambda1}")
    p.add_argument("--lambda2", type=float, default=None,
                   help=f"reflectance gradient weight (Eq. 15); paper {cfg.loss.lambda2}")
    p.add_argument("--lambda3", type=float, default=None,
                   help=f"illumination smoothness weight (Eq. 16); paper {cfg.loss.lambda3}")
    p.add_argument("--theta", type=float, default=None,
                   help=f"structure-aware weight (Eq. 16); paper {cfg.loss.theta}")
    # GAP options (this repo's additions).  All default to the paper baseline.
    p.add_argument("--checkerboard", action="store_true",
                   help="GAP-M1: three-view Neighbor2Neighbor sampling "
                        "(replaces gamma + Poisson)")
    p.add_argument("--noise_est", action="store_true",
                   help="GAP-A2: noise estimator (needs --checkerboard)")
    p.add_argument("--n2n_reg", type=float, default=None,
                   help="Neighbor2Neighbor regulariser weight (default 1.0, 0 = off)")
    p.add_argument("--noise_weight", type=float, default=None,
                   help="weight of the inverse-variance cross-view term (default 0.5)")
    p.add_argument("--colour_weight", type=float, default=None,
                   help="chromaticity-preservation weight (default 0 = off)")
    p.add_argument("--gamma_views", action="store_true",
                   help="M1b: three-view sampling plus the paper's gamma pair (needs --checkerboard)")
    p.add_argument("--aux", default="gamma", choices=["gamma", "adagamma", "adagamma_v"],
                   help="auxiliary image (ablation A1); ignored with --checkerboard")
    p.add_argument("--target", default="he", choices=["he", "adagamma_v", "meangamma"],
                   help="brightness target of L_R (ablation A3); he = paper")
    p.add_argument("--target_mean", type=float, default=0.4,
                   help="meangamma target brightness (A3); 0.5 = mean of a histogram-equalised image")
    p.add_argument("--gain_cond", action="store_true",
                   help="A4: condition R-Prox on the noise-gain map 0.05/(L+0.05) (ablation; off = paper)")
    p.add_argument("--curve_iters", type=int, default=0,
                   help="A5: pixel-wise curve estimation in R-Prox, number of curve iterations (0 = paper)")
    p.add_argument("--global_lprox", action="store_true",
                   help="A5: global-context gate in L-Prox (ablation; off = paper)")
    p.add_argument("--priors", action="store_true",
                   help="A6: Multinex luminance/colour prior maps as extra inputs of the proximal nets (off = paper)")
    p.add_argument("--analytic_L", default="", choices=["", "maxrgb", "envelope"],
                   help="A7: analytic initial illumination instead of the learned ID-module head "
                        "(maxrgb, or envelope = max(db6 low-pass of max-RGB, max-RGB)); off = paper")
    p.add_argument("--wavelet_level", type=int, default=3, help="A7 envelope: db6 decomposition level")
    p.add_argument("--exposure", type=float, default=None,
                   help="L3 asymmetric exposure loss weight (ablation; off by default)")
    p.add_argument("--exposure_target", type=float, default=0.6)
    p.add_argument("--exposure_tau", type=float, default=0.7)
    p.add_argument("--show_image", default=None,
                   help="file name in eval_low_dir (e.g. 493.png) to display, not save")
    p.add_argument("--show_every", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def show_best(args, model, device, epoch):
    """Display (not save) input | enhanced | reference for one image, using the
    current best.pth.  Meant for notebooks; skipped silently elsewhere."""
    import copy
    from s2unet.dataset import load_image
    best_path = os.path.join(args.out_dir, "best.pth")
    if not (args.show_image and os.path.exists(best_path)):
        return
    try:
        from IPython.display import display
        from PIL import Image
        import numpy as np
    except ImportError:
        return
    low_path = os.path.join(args.eval_low_dir, args.show_image)
    if not os.path.exists(low_path):
        print(f"[show] {low_path} not found")
        return
    net = copy.deepcopy(model)
    payload = torch.load(best_path, map_location=device)
    net.load_state_dict(payload.get("model", payload))
    net.eval()
    low = load_image(low_path, args.patch_size).unsqueeze(0).to(device)
    out = net.enhance(low).clamp(0, 1)
    panels = [low, out]
    if args.eval_high_dir:
        hp = os.path.join(args.eval_high_dir, args.show_image)
        if os.path.exists(hp):
            panels.append(load_image(hp, args.patch_size).unsqueeze(0).to(device))
    row = torch.cat([p[0] for p in panels], dim=2)               # (3, H, W*n)
    arr = (row.permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    print(f"[show] {args.show_image}: epoch {epoch}, using best.pth "
          f"(epoch {payload.get('epoch', '?')}, PSNR {payload.get('best_psnr', 0):.3f}); "
          f"input | enhanced" + (" | reference" if len(panels) == 3 else ""))
    display(Image.fromarray(arr))


@torch.no_grad()
def evaluate(model, loader, device):
    """PSNR / SSIM on a paired set.  Monitoring only."""
    model.eval()
    psnr_rgb, ssim_rgb = AverageMeter(), AverageMeter()
    psnr_y, ssim_y = AverageMeter(), AverageMeter()
    for batch in loader:
        low = batch["low"].to(device)
        high = batch["high"].to(device)
        enhanced = model.enhance(low)
        for i in range(low.shape[0]):
            psnr_rgb.update(psnr(enhanced[i], high[i], "rgb"))
            ssim_rgb.update(ssim(enhanced[i], high[i], "rgb"))
            psnr_y.update(psnr(enhanced[i], high[i], "y"))
            ssim_y.update(ssim(enhanced[i], high[i], "y"))
    model.train()
    return {"psnr_rgb": psnr_rgb.avg, "ssim_rgb": ssim_rgb.avg,
            "psnr_y": psnr_y.avg, "ssim_y": ssim_y.avg}


def main():
    args = parse_args()
    cfg = get_config()

    # Apply any loss-weight overrides before anything reads the config.
    overrides = {}
    for name in ("mu", "lambda1", "lambda2", "lambda3", "theta"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg.loss, name, value)
            overrides[name] = value
    if args.gamma is not None:
        cfg.degradation.gamma = args.gamma
        overrides["gamma"] = args.gamma
    if args.checkerboard:
        cfg.degradation.use_checkerboard = True
        overrides["use_checkerboard"] = True
    if args.noise_est:
        cfg.degradation.use_noise_estimator = True
        overrides["use_noise_estimator"] = True
    if args.n2n_reg is not None:
        cfg.degradation.n2n_reg_weight = args.n2n_reg
        overrides["n2n_reg_weight"] = args.n2n_reg
    if args.noise_weight is not None:
        cfg.degradation.noise_weight = args.noise_weight
        overrides["noise_weight"] = args.noise_weight
    if args.colour_weight is not None:
        cfg.loss.colour_weight = args.colour_weight
        overrides["colour_weight"] = args.colour_weight
    if args.gamma_views:
        cfg.degradation.use_gamma_views = True
        overrides["use_gamma_views"] = True
    cfg.degradation.aux_mode = args.aux
    if args.aux != "gamma":
        overrides["aux_mode"] = args.aux
    if args.gain_cond:
        cfg.model.use_gain_cond = True
        overrides["gain_cond"] = True
    if args.curve_iters > 0:
        cfg.model.curve_iters = args.curve_iters
        overrides["curve_iters"] = args.curve_iters
    if args.global_lprox:
        cfg.model.use_global_lprox = True
        overrides["global_lprox"] = True
    if args.priors:
        cfg.model.use_priors = True
        overrides["priors"] = True
    if args.analytic_L:
        cfg.model.analytic_L = args.analytic_L
        cfg.model.wavelet_level = args.wavelet_level
        overrides["analytic_L"] = args.analytic_L
        if args.analytic_L == "envelope":
            overrides["wavelet_level"] = args.wavelet_level
    cfg.loss.target_mode = args.target
    cfg.loss.target_mean = args.target_mean
    if args.target == "meangamma":
        overrides["target_mean"] = args.target_mean
    if args.target != "he":
        overrides["target"] = args.target
    if args.exposure is not None and args.exposure > 0:
        cfg.loss.use_asym_exposure = True
        cfg.loss.exp_weight = args.exposure
        cfg.loss.exp_target = args.exposure_target
        cfg.loss.exp_tau = args.exposure_tau
        overrides["exposure"] = args.exposure
    if args.no_gamma:
        cfg.degradation.use_gamma_auxiliary = False
        overrides["use_gamma_auxiliary"] = False

    set_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # ---------------------------------------------------------------- data --
    train_set = LowLightTrainDataset(args.train_dir, size=args.patch_size)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    eval_loader = None
    if args.eval_low_dir and args.eval_high_dir:
        # Monitoring only.  Final numbers should come from evaluate.py, which
        # defaults to the native resolution like the authors' test.py.
        eval_set = PairedTestDataset(args.eval_low_dir, args.eval_high_dir,
                                     size=args.patch_size)
        eval_loader = DataLoader(eval_set, batch_size=1, shuffle=False,
                                 num_workers=0)

    # --------------------------------------------------------------- model --
    model = S2UNet(cfg).to(device)
    criterion = S2UNetLoss(cfg).to(device)
    print("GAP flags         :", model.gap_flags)

    # Sec. IV-A1: AdamW, lr = 0.001, betas = (0.9, 0.999), fixed (no scheduler).
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=cfg.train.betas,
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    best_psnr = -1.0
    if args.resume and os.path.isfile(args.resume):
        payload = torch.load(args.resume, map_location=device)
        model.load_state_dict(payload["model"])
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        start_epoch = payload.get("epoch", 0)
        best_psnr = payload.get("best_psnr", -1.0)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    print(f"Device            : {device}")
    print(f"Training images   : {len(train_set)}  (low-light only)")
    print(f"Trainable params  : {count_parameters(model):,} "
          f"({count_parameters(model) / 1e6:.4f} M)   paper Table VI: 0.1487 M")
    print(f"Unfolding stages T: {cfg.model.num_stages}")
    print(f"Gamma / s         : {cfg.degradation.gamma} / "
          f"{cfg.degradation.poisson_scale:g}")
    print(f"Auxiliary image   : "
          + ("I_n = I_l ** gamma  (paper)" if cfg.degradation.use_gamma_auxiliary
             else "I_n = I_l  (NULL CONTROL, no gamma transform)"))
    print(f"Loss weights      : lambda1={cfg.loss.lambda1} "
          f"lambda2={cfg.loss.lambda2} lambda3={cfg.loss.lambda3} "
          f"theta={cfg.loss.theta} mu={cfg.loss.mu}")
    if overrides:
        print(f"  (overridden from the command line: {overrides})")

    with open(os.path.join(args.out_dir, "config.json"), "w") as fh:
        json.dump({"config": cfg.to_dict(), "args": vars(args)}, fh, indent=2)

    log_path = os.path.join(args.out_dir, "train_log.txt")

    # ------------------------------------------------------------ training --
    for epoch in range(start_epoch, args.epochs):
        meters = {}
        t0 = time.time()
        bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}",
                   leave=False)

        for batch in bar:
            low = batch["low"].to(device, non_blocking=True)

            out = model(low, inject_noise=True)      # Alg. 1 lines 1-4
            terms = criterion(out)                   # Eq. (11)
            loss = terms["L_total"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               cfg.train.grad_clip)
            optimizer.step()                         # Alg. 1 line 5

            for key, value in terms.items():
                meters.setdefault(key, AverageMeter()).update(value.item(),
                                                              low.shape[0])
            bar.set_postfix(total=f"{meters['L_total'].avg:.4f}")

        summary = " ".join(f"{k}={m.avg:.4f}" for k, m in meters.items())
        line = (f"epoch {epoch + 1:3d}/{args.epochs}  "
                f"{summary}  ({time.time() - t0:.1f}s)")

        if eval_loader is not None and (epoch + 1) % args.eval_every == 0:
            metrics = evaluate(model, eval_loader, device)
            line += ("  |  PSNR(RGB) {psnr_rgb:.3f} SSIM(RGB) {ssim_rgb:.4f}"
                     "  PSNR(Y) {psnr_y:.3f} SSIM(Y) {ssim_y:.4f}"
                     ).format(**metrics)
            if metrics["psnr_rgb"] > best_psnr:
                best_psnr = metrics["psnr_rgb"]
                save_checkpoint(os.path.join(args.out_dir, "best.pth"), model,
                                optimizer, epoch + 1,
                                {"best_psnr": best_psnr, "metrics": metrics})
                line += "   <- best"

        print(line)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

        save_checkpoint(os.path.join(args.out_dir, "last.pth"), model,
                        optimizer, epoch + 1, {"best_psnr": best_psnr})
        if args.show_image and (epoch + 1) % args.show_every == 0:
            show_best(args, model, device, epoch + 1)
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                os.path.join(args.out_dir, f"epoch_{epoch + 1:03d}.pth"),
                model, optimizer, epoch + 1, {"best_psnr": best_psnr})

    print("Training finished. Checkpoints in", args.out_dir)


if __name__ == "__main__":
    main()
