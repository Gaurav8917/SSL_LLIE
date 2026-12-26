"""CPU test on made-up images:  python -m rtv_phase.smoke_test"""
import os                                                      # paths
from dataclasses import replace                                # copy settings
import subprocess                                              # run the scripts
import sys                                                     # python executable
import tempfile                                                # temporary folder

import numpy as np                                             # arrays
import torch                                                   # tensors
from PIL import Image                                          # write images

from run1_phase.losses import total_loss                       # original loss, for comparison

from .anchor import loss_total, patch_anchor                   # loss 2 choices
from .config import Config                                     # settings
from .rtv import diff_x, diff_x_t, diff_y, diff_y_t, illumination, reflectance, solve, weight   # pieces under test
from .start import build_start                                 # start state


def scene(h, w, k=0):
    """Dark image with one bright box and fine stripes."""
    img = torch.full((1, 1, h, w), 0.05)                                            # dark background
    img[..., h // 8:h // 2, w // 8:w // 2] = 0.20                                   # box with strong edges
    stripes = 0.10 + 0.04 * torch.sign(torch.sin(2 * np.pi * torch.arange(w) / 8 + k))   # fine texture
    img[..., 5 * h // 8:7 * h // 8, :] = stripes                                    # stripe band
    return torch.cat([img, 0.8 * img, 0.6 * img], dim=1)                            # colour image


def main():
    torch.manual_seed(0)                                                            # repeatable
    cfg = Config()                                                                  # settings
    a, b = torch.rand(1, 1, 9, 11).double(), torch.rand(1, 1, 9, 11).double()       # random maps
    bx, by = b.clone(), b.clone()                                                   # copies
    bx[..., -1], by[..., -1, :] = 0, 0                                              # border links are zero
    assert torch.allclose((diff_x(a) * bx).sum(), (a * diff_x_t(bx)).sum())         # transpose is right
    assert torch.allclose((diff_y(a) * by).sum(), (a * diff_y_t(by)).sum())         # transpose is right
    x = (scene(32, 40) * 4).double()                                                # small image
    wx, wy = weight(diff_x(x), 3.0, cfg), weight(diff_y(x), 3.0, cfg)               # real weights
    s = solve(x, wx, wy, cfg)                                                       # fast solver
    n = 32 * 40                                                                     # pixels
    eye = torch.eye(n, dtype=torch.float64)                                         # full matrix version
    Dx = diff_x(eye.view(n, 1, 32, 40)).view(n, n).t()                              # difference matrix, across
    Dy = diff_y(eye.view(n, 1, 32, 40)).view(n, n).t()                              # difference matrix, down
    A = eye + cfg.rtv_lambda * (Dx.t() @ torch.diag(wx.flatten()) @ Dx + Dy.t() @ torch.diag(wy.flatten()) @ Dy)
    exact = torch.linalg.solve(A, x[0].view(3, n).t()).t().view_as(x)               # direct answer
    err = (s - exact).abs().max().item()                                            # solver error
    assert err < 1e-3, err                                                          # must be accurate
    print(f"solver matches the direct answer (max error {err:.1e})")
    img = scene(96, 128)                                                            # test scene
    L = illumination(img, cfg)                                                      # RTV illumination
    band = L[0, 0, 66:78, 20:108]                                                   # inside stripes
    jump = (L[0, 0, 24, 20] - L[0, 0, 24, 10]).item()                               # box edge
    assert band.std() / band.mean() < 0.08 and jump > 0.10, (band.std().item(), jump)   # texture gone, edge kept
    R = reflectance(img, L, cfg)                                                    # reflectance
    assert R.max() > 1.0 and torch.allclose(R * L, img, atol=1e-5)                  # values above 1 are kept
    cfg.c_target = 1.2                                                              # any value for the test
    st = build_start(img, L, cfg)                                                   # start state
    free = (st["R_start"] < 1).all(dim=1, keepdim=True).expand_as(img)              # pixels that were not clipped
    assert torch.allclose((st["R_start"] * st["L_start"])[free], img[free], atol=1e-4)   # start rebuilds J
    assert torch.equal(st["L0"], L.clamp_min(cfg.l_floor))                          # noise map uses the real gain F / L
    print("RTV removes stripes, keeps the edge; start state is consistent")
    check = Config(c_target=1.2, w4=0.1, w5=0.1)                                    # any weights for the test
    out = {**build_start(img, L, check), "R": st["R_start"] * 0.9, "L": st["L_start"]}   # a made-up output
    full = loss_total(out, img, check)                                              # old loss
    gone = loss_total(out, img, replace(check, anchor="none"))                      # loss 2 removed
    same = total_loss(out, img, check)                                              # original function
    assert torch.allclose(full, same["L_total"]) and torch.allclose(full - gone, check.w2 * same["L2"])   # only loss 2 differs
    assert torch.allclose(patch_anchor(out["R"], out["R"].max(dim=1, keepdim=True)[0], 8), torch.tensor(0.0))   # zero when equal
    print("loss 2 switch changes only loss 2")
    with tempfile.TemporaryDirectory() as root:                                     # tiny fake dataset
        def save(sub, name, t):
            os.makedirs(os.path.join(root, sub), exist_ok=True)                     # folder
            Image.fromarray((t[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)).save(os.path.join(root, sub, name))
        for k in range(4):                                                          # training images
            save("our485/low", f"{k}.png", scene(96, 128, k) + 0.01 * torch.randn(1, 3, 96, 128))
        for name in ("1.png", "493.png"):                                           # test pairs
            save("eval15/low", name, scene(96, 128))
            save("eval15/high", name, 4 * scene(96, 128))

        def run(*args):
            r = subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True)   # run a script
            assert r.returncode == 0, r.stderr[-2000:]                              # must succeed
            print(r.stdout.strip().splitlines()[-1])                                # last line

        rd, run_dir = os.path.join(root, "rdm"), os.path.join(root, "run")          # outputs
        run("rtv_phase.train_rdm", "--lol_dir", root, "--out_dir", rd, "--epochs", "2", "--batch_size", "2", "--device", "cpu")
        for target in ("old", "stable"):                                            # both formulas
            run("rtv_phase.train", "--lol_dir", root, "--rdm_dir", rd, "--out_dir", run_dir, "--epochs", "2",
                "--batch_size", "2", "--patch_size", "64", "--target", target, "--device", "cpu")
        for anchor in ("none", "patch"):                                            # loss 2 choices
            run("rtv_phase.train", "--lol_dir", root, "--rdm_dir", rd, "--out_dir", os.path.join(root, anchor), "--epochs", "2",
                "--batch_size", "2", "--patch_size", "64", "--anchor", anchor, "--device", "cpu")
        run("rtv_phase.evaluate", "--run_dir", run_dir, "--out_dir", os.path.join(root, "eval"), "--device", "cpu",
            "--paired", f"v1={root}/eval15/low,{root}/eval15/high")
        run("rtv_phase.preview", "--lol_dir", root, "--out", os.path.join(root, "p.png"), "--c_images", "4", "--device", "cpu")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
