"""Train the Phase 5 decomposition (proposal v4, sections 1-4 and 9). Self-supervised: only low-light images are
used for the loss. A held-out validation split (with references, used only for monitoring and checkpoint choice)
is taken from our485; the external test set is evaluated once at the end, if given.

Run from the repository root:   python -m phase5.train --train_dir .../our485/low --train_high_dir .../our485/high ...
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

from .config import PRESETS, Phase5Config
from .data import NamedLowDataset, NamedPairDataset, make_split, save_split
from .enhance import enhancer_loss
from .losses import Phase5Loss, make_gain_view, make_views
from .model import Phase5Net


def parse_args():
    p = argparse.ArgumentParser(description="Phase 5 decomposition (v4)")
    p.add_argument("--train_dir", required=True, help="LOL-v1 our485/low")
    p.add_argument("--train_high_dir", default=None, help="our485/high; gives references for the validation split")
    p.add_argument("--val_count", type=int, default=50, help="v4 section 9: 50 images held out for validation")
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--test_low_dir", default=None, help="external test low images, evaluated ONCE at the end")
    p.add_argument("--test_high_dir", default=None)
    p.add_argument("--test_size", type=int, default=256, help="0 = native resolution")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--patch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--show_image", default=None, help="file name inside the validation split (default: its first image)")
    p.add_argument("--show_every", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    d = Phase5Config()
    for name in ("init", "eps_L", "r_max", "d_L", "d_R", "damping_eps", "tau_init", "clean_view_prob",
                 "w_rec", "w_cons", "w_tv", "w_pen", "num_stages", "tv_weight", "tv_kappa", "w_eq", "gain_min", "gain_grid",
                 "w_il", "lambda_entropy", "lambda_ls", "theta", "projection",
                 "w_wp", "w_chroma", "w_tvk", "chroma_sigma", "chroma_min_sum", "chroma_max_grad", "wp_kernel", "wp_stride",
                 "wls_lambda", "wls_alpha", "wls_eps", "wls_guide_offset", "wls_iters", "bil_radius", "bil_sigma_s", "bil_sigma_r",
                 "gauss_s1", "gauss_s2", "gauss_s3", "helpers", "enhancer", "enh_start", "enh_lambda_start", "enh_lambda_end",
                 "enh_lambda_epochs", "enh_channels", "w_enh_exp", "w_enh_tv", "enh_exp_target", "ellie_eps", "le_iters",
                 "tv_form", "tv_xexp_lambda", "tv_mean_k", "tv_norm_k"):
        p.add_argument(f"--{name}", type=type(getattr(d, name)),
                       default=(None if name in PRESETS["v5"] else getattr(d, name)),
                       choices={"tv_weight": ["detached_per_channel", "uniform", "one_minus_L", "unit_reflectance"],
                                "init": ["interim_maxrgb", "three_filter"], "projection": ["hard", "straight_through"],
                                "helpers": ["none", "multinex_ellie"], "enhancer": ["on", "off"],
                                "tv_form": ["tv", "xexp"]}.get(name))
    p.add_argument("--loss_set", choices=sorted(PRESETS), default="v5",
                   help="v5 = v5 plan losses (default); s2unet_anchors = the previous default; flags given explicitly always win")
    p.add_argument("--select", choices=["val_loss", "psnr"], default="val_loss",
                   help="how best.pth is chosen. val_loss (default, user's step 10) = lowest label-free validation loss, no reference "
                        "images used; psnr = highest validation PSNR against the references (uses ground truth)")
    p.add_argument("--no_rec_all_states", action="store_true", help="reconstruction at the last stage only")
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
def validation_loss(model, criterion, dataset, cfg, device, seed=1234):
    """Label-free validation loss: the decomposition loss (plus the enhancer loss once the enhancer is active) on the
    validation images only, with FIXED noise (seeded, so every epoch sees the same noisy views). No reference image is used."""
    from s2unet.utils import AverageMeter as _AM
    was_training = model.training
    model.eval()
    meter = _AM()
    devs = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(seed)
        for i in range(len(dataset)):
            low = dataset[i]["low"].unsqueeze(0).to(device)
            v1, v2 = make_views(low, cfg)
            o1, o2 = model(v1), model(v2)
            val = criterion(o1, o2, low)["L_total"].item()
            if model.enh_active:
                val += enhancer_loss(model.run_enhancer(o1), cfg)["L_enh_total"].item()
            meter.update(val)
    model.train(was_training)
    return meter.avg


def enhancer_lambda(epoch1: int, cfg) -> float:
    """lambda(t): enh_lambda_start at epoch enh_start, linear to enh_lambda_end at epoch enh_start + enh_lambda_epochs - 1 (61..90), then fixed."""
    t = min(1.0, max(0.0, (epoch1 - cfg.enh_start) / max(1, cfg.enh_lambda_epochs - 1)))   # reaches the end value at the last schedule epoch (90)
    return cfg.enh_lambda_start + t * (cfg.enh_lambda_end - cfg.enh_lambda_start)


@torch.no_grad()
def show_panel(models, dataset, name, out_dir, epoch, device):
    """One row per model in `models` = [(label, model), ...]:
    input | enhanced (R_T) | L_T | reference, for one validation image. Saved as a PNG and shown in a notebook."""
    from PIL import Image
    idx = dataset.names.index(name)
    item = dataset[idx]
    low = item["low"].unsqueeze(0).to(device)
    rows = []
    for label, m in models:
        was_training = m.training
        m.eval()
        out = m(low)
        enh = m.enhance(low)
        extra = [m.run_enhancer(out)["L_enh"].repeat(1, 3, 1, 1)] if m.enh_active else []
        m.train(was_training)
        ell = out["L"].clamp(0, 1).repeat(1, 3, 1, 1)
        panels = [low, enh, ell] + extra + ([item["high"].unsqueeze(0).to(device)] if "high" in item else [])
        rows.append(torch.cat([q[0] for q in panels], dim=2))
    arr = (torch.cat(rows, dim=1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    os.makedirs(os.path.join(out_dir, "panels"), exist_ok=True)
    img = Image.fromarray(arr)
    img.save(os.path.join(out_dir, "panels", f"epoch_{epoch:03d}.png"))
    active = any(m.enh_active for _, m in models)
    print(f"[show] {name}: epoch {epoch}. Columns: input | enhanced ({'R_T x L_enh' if active else 'R_T'}) | L_T"
          + (" | L_enh" if active else "") + (" | reference" if "high" in item else ""))
    for i, (label, _) in enumerate(models):
        print(f"       row {i + 1}: {label}")
    try:
        from IPython.display import display
        display(img)
    except ImportError:
        pass


def main():
    args = parse_args()
    for k, v in PRESETS[args.loss_set].items():       # weights not given on the command line come from the loss set
        if getattr(args, k) is None:
            setattr(args, k, v)
    cfg = Phase5Config(loss_set=args.loss_set, **{k: getattr(args, k) for k in ("init", "eps_L", "r_max", "d_L", "d_R", "damping_eps",
                                                         "tau_init", "clean_view_prob", "w_rec", "w_cons", "w_tv",
                                                         "w_pen", "num_stages", "tv_weight", "tv_kappa", "w_eq", "gain_min", "gain_grid",
                 "w_il", "lambda_entropy", "lambda_ls", "theta", "projection",
                 "w_wp", "w_chroma", "w_tvk", "chroma_sigma", "chroma_min_sum", "chroma_max_grad", "wp_kernel", "wp_stride",
                 "wls_lambda", "wls_alpha", "wls_eps", "wls_guide_offset", "wls_iters", "bil_radius", "bil_sigma_s", "bil_sigma_r",
                 "gauss_s1", "gauss_s2", "gauss_s3", "helpers", "enhancer", "enh_start", "enh_lambda_start", "enh_lambda_end",
                 "enh_lambda_epochs", "enh_channels", "w_enh_exp", "w_enh_tv", "enh_exp_target", "ellie_eps", "le_iters",
                 "tv_form", "tv_xexp_lambda", "tv_mean_k", "tv_norm_k")})
    cfg.rec_all_states = not args.no_rec_all_states
    set_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    train_names, val_names = make_split(args.train_dir, args.val_count, args.split_seed)
    save_split(os.path.join(args.out_dir, "split.json"), train_names, val_names, args.split_seed)
    train_set = NamedLowDataset(args.train_dir, train_names, args.patch_size)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=(device.type == "cuda"))
    val_set = val_loader = None
    if val_names and args.train_high_dir:
        val_set = NamedPairDataset(args.train_dir, args.train_high_dir, val_names, args.patch_size)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)
    elif val_names:
        val_set = NamedLowDataset(args.train_dir, val_names, args.patch_size)
        print("NOTE: no --train_high_dir, so no PSNR is shown. best.pth is still chosen label-free (--select val_loss).")
    if val_set is None:
        print("WARNING: no validation split (--val_count 0): best.pth will not be written, only last.pth.")
    elif args.select == "psnr" and val_loader is None:
        print("WARNING: --select psnr needs --train_high_dir; best.pth will not be written, only last.pth.")
    show_name = args.show_image or (val_names[0] if val_names else None)

    model = Phase5Net(cfg).to(device)
    criterion = Phase5Loss(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)

    print(f"Device            : {device}")
    print(f"Training images   : {len(train_set)}  (validation split: {len(val_names)}, seed {args.split_seed})")
    print(f"Trainable params  : {count_parameters(model):,} ({count_parameters(model) / 1e6:.4f} M)")
    print(f"Start             : {cfg.init}  (interim)  eps_L={cfg.eps_L} R_max={cfg.r_max} d_L={cfg.d_L} d_R={cfg.d_R}")
    print(f"Damped updates    : eps={cfg.damping_eps}, tau init {cfg.tau_init}, stages T={cfg.num_stages}")
    print(f"Loss weights      : rec={cfg.w_rec} cons={cfg.w_cons} tv={cfg.w_tv} pen={cfg.w_pen} (interim); TV weight: {cfg.tv_weight}")
    print(f"Pipeline          : helpers={cfg.helpers} | enhancer={cfg.enhancer} (from epoch {cfg.enh_start}, lambda {cfg.enh_lambda_start}->{cfg.enh_lambda_end} over {cfg.enh_lambda_epochs}) | best.pth chosen by: {args.select}")
    print(f"Loss set          : {cfg.loss_set} | w_wp={cfg.w_wp} w_chroma={cfg.w_chroma} w_tvk={cfg.w_tvk} | R smoothness form: {cfg.tv_form}"
          + (f" (lambda={cfg.tv_xexp_lambda}, mean k={cfg.tv_mean_k}, norm k={cfg.tv_norm_k})" if cfg.tv_form == "xexp" else ""))
    print(f"Anchors (S2UNet)  : w_il={cfg.w_il} lambda_entropy={cfg.lambda_entropy} lambda_ls={cfg.lambda_ls} theta={cfg.theta} | projection={cfg.projection} | w_eq={cfg.w_eq}")
    with open(os.path.join(args.out_dir, "config.json"), "w") as fh:
        json.dump({"phase5": cfg.to_dict(), "args": vars(args)}, fh, indent=2)

    log_path = os.path.join(args.out_dir, "train_log.txt")
    if os.path.exists(log_path):  # never append to the log of an earlier start
        os.replace(log_path, log_path.replace(".txt", f".old_{int(time.time())}.txt"))
    best_psnr = -1.0
    best_val = float("inf")
    prev_phase = -1
    wrote_best = False                     # best.pth of THIS run only; an old file in out_dir is never used
    best_model, best_epoch = None, 0       # in-memory copy of the best-so-far model, only used for the panel
    for epoch in range(args.epochs):
        t0, meters = time.time(), {}
        enh_on = model.enh is not None and (epoch + 1) >= cfg.enh_start
        # phase 0: decomposition only; 1: enhancer on, lambda still changing (not eligible for best.pth); 2: lambda fixed
        phase = 0 if not enh_on else (1 if (epoch + 1) < cfg.enh_start + cfg.enh_lambda_epochs else 2)
        if phase != prev_phase and phase == 2:
            best_val = float("inf")          # the loss now contains the enhancer terms: start a new comparison
        prev_phase = phase
        model.set_enhancer(enh_on, enhancer_lambda(epoch + 1, cfg) if enh_on else cfg.enh_lambda_start)
        for batch in tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}", leave=False):
            low = batch["low"].to(device, non_blocking=True)
            v1, v2 = make_views(low, cfg)
            out1, out2 = model(v1), model(v2)
            if cfg.w_eq > 0:
                gain, v3 = make_gain_view(low, cfg)                  # V3 = I * G, equivariance only (v4 section 6)
                terms = criterion(out1, out2, low, out3=model(v3), gain=gain)
            else:
                terms = criterion(out1, out2, low)
            loss = terms["L_total"]
            if enh_on:                                               # C2 trains on detached R_T, L_T: no gradient into the decomposition
                eterms = enhancer_loss(model.run_enhancer(out1), cfg)
                loss = loss + eterms["L_enh_total"]
                terms = {**terms, "L_enh_total": eterms["L_enh_total"].detach(), "L_exp": eterms["L_exp"], "L_tvE": eterms["L_tvE"]}
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            for k, v in terms.items():
                meters.setdefault(k, AverageMeter()).update(v.item(), low.shape[0])
        line = (f"epoch {epoch + 1:3d}/{args.epochs}  " + " ".join(f"{k}={m.avg:.4f}" for k, m in meters.items())
                + f"  tau_R={[round(x, 2) for x in model.tau_r.tolist()]} tau_L={[round(x, 2) for x in model.tau_l.tolist()]}"
                + f"  ({time.time() - t0:.1f}s)")
        vl, better, m = None, False, None
        if val_set is not None:
            vl = validation_loss(model, criterion, val_set, cfg, device)
            line += f"  |  val_loss={vl:.4f}" + (f" (enhancer on, lambda={float(model.enh_lambda):.2f})" if enh_on else "")
        if val_loader is not None:                  # references exist: PSNR / SSIM are MONITORED (and used only if --select psnr)
            m = evaluate(model, val_loader, device)
            line += ("  |  PSNR(RGB) {psnr_rgb:.3f} SSIM(RGB) {ssim_rgb:.4f}  PSNR(Y) {psnr_y:.3f} SSIM(Y) {ssim_y:.4f}"
                     ).format(**m)
        if args.select == "psnr" and m is not None:
            better = m["psnr_rgb"] > best_psnr
        elif args.select == "val_loss" and vl is not None:
            # label-free: lowest validation loss. Epochs 61-90 (lambda changing) are not eligible; from epoch 91 the loss
            # contains the enhancer terms, so the comparison starts again. Until then best.pth is the best decomposition-only epoch.
            better = phase != 1 and vl < best_val
        if m is not None:
            best_psnr = max(best_psnr, m["psnr_rgb"])
        if vl is not None and phase != 1:
            best_val = min(best_val, vl)
        if better:
            save_checkpoint(os.path.join(args.out_dir, "best.pth"), model, optimizer, epoch + 1,
                            {"val_loss": vl, "metrics": m,
                             "selected_on": "label-free validation loss" if args.select == "val_loss" else "validation PSNR"})
            wrote_best = True
            best_epoch = epoch + 1
            if show_name:
                best_model = copy.deepcopy(model).eval()
            line += "   <- best (validation)"
        print(line)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")
        save_checkpoint(os.path.join(args.out_dir, "last.pth"), model, optimizer, epoch + 1, {"best_psnr": best_psnr, "best_val_loss": best_val})
        if show_name and (epoch + 1) % args.show_every == 0:
            rows = [(f"current model (epoch {epoch + 1})", model)]
            if best_model is not None:
                rows.append((f"best-so-far ({'label-free val loss' if args.select == 'val_loss' else 'val PSNR'}, epoch {best_epoch})", best_model))
            show_panel(rows, val_set, show_name, args.out_dir, epoch + 1, device)
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(os.path.join(args.out_dir, f"epoch_{epoch + 1:03d}.pth"), model, optimizer, epoch + 1)

    if args.test_low_dir and args.test_high_dir:  # v4 section 9: external test evaluated once, at the end
        test = DataLoader(PairedTestDataset(args.test_low_dir, args.test_high_dir,
                                            size=args.test_size or None), batch_size=1)
        res = {"last": evaluate(model, test, device)}
        best_path = os.path.join(args.out_dir, "best.pth")
        if wrote_best and os.path.exists(best_path):
            model.load_state_dict(torch.load(best_path, map_location=device)["model"])
            res["best_on_validation"] = evaluate(model, test, device)
        print("FINAL TEST (after training, nothing chosen from it):", json.dumps(res))
        with open(os.path.join(args.out_dir, "test_results.json"), "w") as fh:
            json.dump(res, fh, indent=1)
    print("Training finished. Checkpoints in", args.out_dir)


if __name__ == "__main__":
    main()
