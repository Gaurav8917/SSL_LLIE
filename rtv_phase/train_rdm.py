"""Stage 1 and 2: static RTV on the training images, then train RDM on their reflectance (low-light images only).
  python -m rtv_phase.train_rdm --lol_dir <LOL> --out_dir <out>"""
import argparse                                                # command line
import os                                                      # paths
import time                                                    # timing

import torch                                                   # tensors

from .common import decompose_folder                           # RTV on a folder
from .config import Config                                     # settings
from .rdm import ReflectanceRDM, noise_loss                    # denoiser and its loss
from .rtv import reflectance                                   # R = I / L


def main():   # command-line entry
    p = argparse.ArgumentParser(description="Train RDM on reflectance")            # options
    p.add_argument("--lol_dir", required=True)                                     # dataset root
    p.add_argument("--out_dir", required=True)                                     # where to save
    p.add_argument("--epochs", type=int, default=200)                              # passes over the data
    p.add_argument("--batch_size", type=int, default=8)                            # images per step
    p.add_argument("--lr", type=float, default=1e-4)                               # learning rate (paper)
    p.add_argument("--weight_decay", type=float, default=3e-4)                     # paper value
    p.add_argument("--seed", type=int, default=0)                                  # repeatable run
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")   # GPU if present
    a = p.parse_args()                                                             # read options
    torch.manual_seed(a.seed)                                                      # fix randomness
    device, cfg = torch.device(a.device), Config()                                 # device and settings
    os.makedirs(a.out_dir, exist_ok=True)                                          # output folder

    t0 = time.time()                                                               # start clock
    print("static RTV on the training images ...", flush=True)                      # stage 1
    names, images, lights = decompose_folder(os.path.join(a.lol_dir, "our485", "low"), cfg, device)  # fixed step
    if len({tuple(x.shape) for x in images}) != 1:                                 # batches need one size
        raise ValueError("training images must have the same size")
    data, light = torch.cat(images).to(device), torch.cat(lights).to(device)       # all images and illuminations
    torch.save({"names": names, "L": light.cpu()}, os.path.join(a.out_dir, "train_L.pt"))   # reused by train.py
    print(f"{len(names)} images decomposed in {time.time() - t0:.0f} s", flush=True)

    model = ReflectanceRDM(cfg.r_max).to(device)                                   # denoiser
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)   # optimiser
    batches = [slice(i, i + a.batch_size) for i in range(0, len(names), a.batch_size)]  # fixed order
    log = open(os.path.join(a.out_dir, "rdm_log.txt"), "w")                        # log file
    t0 = time.time()                                                               # restart clock
    for epoch in range(1, a.epochs + 1):                                           # training passes
        total = 0.0                                                                # loss sum
        for s in batches:                                                          # each batch
            R = reflectance(data[s].float() / 255.0, light[s].float(), cfg)        # noisy reflectance
            loss = noise_loss(model, R)[0]                                         # self-supervised loss
            opt.zero_grad()                                                        # clear gradients
            loss.backward()                                                        # compute gradients
            opt.step()                                                             # update RDM
            total += loss.item() * R.shape[0]                                      # collect loss
        if epoch == 1 or epoch % 10 == 0 or epoch == a.epochs:                     # report and save
            with torch.no_grad():                                                  # display only
                R = reflectance(data[::32].float() / 255.0, light[::32].float(), cfg)   # a few images
                change = (model(R) - R).std().item()                               # how much is changed
            line = f"epoch {epoch:3d}/{a.epochs}  loss {total / len(names):.5f}  removed(std) {change:.4f}  {time.time() - t0:.0f} s"
            print(line, flush=True)                                                # show
            log.write(line + "\n")                                                 # store
            log.flush()                                                            # write now
            torch.save({"model": model.state_dict()}, os.path.join(a.out_dir, "rdm.pth"))   # save weights


if __name__ == "__main__":   # run as a script
    main()   # start
