"""Trains the RDM denoiser on the low-light training images only, then sets the brightness constant c on the denoised images.
The main network is NOT trained here; it keeps the weights of fixing_model_phase.

  python -m rdm_phase.train_rdm --lol_dir <LOL root> --out_dir <out>

Settings from NSR-NET: 1001 epochs, batches of 8 in fixed order at native size, no augmentation,
Adam, lr 1e-4, weight decay 3e-4, loss weights 400 (pair terms) and 10 (smoothness)."""
import argparse
import json
import os
import time

import torch

from run1_phase.config import Config
from run1_phase.data import list_names, load_image
from run1_phase.target import set_c, target_samples

from .rdm import RDM, noise_loss


def main():
    p = argparse.ArgumentParser(description="Train the RDM denoiser (low-light images only)")
    p.add_argument("--lol_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=1001)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)

    low_dir = os.path.join(a.lol_dir, "our485", "low")
    names = list_names(low_dir)
    images = [(load_image(os.path.join(low_dir, n)) * 255).round().to(torch.uint8) for n in names]
    if len({tuple(i.shape) for i in images}) != 1:
        raise ValueError("training images must all have the same size (batches are built at native size)")
    data = torch.stack(images).to(device)                                     # 8-bit in memory, converted per batch
    print(f"{len(names)} low-light training images, size {tuple(data.shape[-2:])}")

    model = RDM().to(device)
    print(f"RDM parameters: {sum(q.numel() for q in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=a.weight_decay)
    log = open(os.path.join(a.out_dir, "train_log.txt"), "w")
    batches = [slice(i, i + a.batch_size) for i in range(0, len(names), a.batch_size)]
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        total = torch.zeros(4, device=device)
        for s in batches:
            x = data[s].float() / 255.0
            out = noise_loss(model, x)
            opt.zero_grad()
            out[0].backward()
            opt.step()
            total += torch.stack([v.detach() for v in out]) * x.shape[0]
        if epoch == 1 or epoch % 10 == 0 or epoch == a.epochs:
            loss, res, cons, sm = (total / len(names)).tolist()
            with torch.no_grad():                                             # display only: how much the denoiser changes the images
                x = data[:: max(1, len(names) // 16)].float() / 255.0
                d = model(x) - x
            line = (f"epoch {epoch:4d}/{a.epochs}  loss {loss:.5f}  res {res:.3e}  cons {cons:.3e}  smooth {sm:.3e}  "
                    f"removed(std) {d.std().item() * 255:.3f}/255  brightness change {d.mean().item() * 255:+.3f}/255  {time.time() - t0:.0f} s")
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            torch.save({"model": model.state_dict(), "epoch": epoch}, os.path.join(a.out_dir, "rdm.pth"))

    # brightness constant c, measured the same way as in run1_phase but on RDM-denoised images
    cfg = Config()
    model.eval()
    with torch.no_grad():
        samples = []
        for i in range(len(names)):
            ratios, old_mean = target_samples(model(data[i:i + 1].float() / 255.0), cfg)
            samples.append((ratios.cpu(), old_mean))
    set_c(samples, cfg)
    json.dump({"c_target": cfg.c_target, "args": vars(a)}, open(os.path.join(a.out_dir, "rdm_config.json"), "w"), indent=2)
    print(f"saved rdm.pth and rdm_config.json -> {a.out_dir}")


if __name__ == "__main__":
    main()
