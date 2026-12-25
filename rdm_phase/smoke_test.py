"""CPU test on synthetic images, no dataset needed:  python -m rdm_phase.smoke_test"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

from .rdm import RDM, diagonal_pair, noise_loss


def scene(h, w, k=0):
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    base = 0.08 + 0.05 * torch.sin(4 * xx + k) * torch.cos(3 * yy)
    return torch.stack([base, 0.8 * base, 0.6 * base]).unsqueeze(0)


def main():
    torch.manual_seed(0)
    # pair downsampler on a known 2x2 block, odd sizes cropped
    x = torch.tensor([[1.0, 2.0], [3.0, 6.0]]).view(1, 1, 2, 2)
    d1, d2 = diagonal_pair(x)
    assert d1.item() == 2.5 and d2.item() == 3.5
    assert diagonal_pair(torch.zeros(1, 3, 61, 83))[0].shape == (1, 3, 30, 41)
    model = RDM()
    assert sum(q.numel() for q in model.parameters()) == 57283, "NSR-NET: 91,535 total - 34,252 (IOM)"
    print("pair downsampler and parameter count ok")
    # training on independent noise must reduce the error to the noise-free image
    clean = scene(64, 96)
    noisy = (clean + 0.02 * torch.randn_like(clean)).clamp(0, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(300):
        loss = noise_loss(model, noisy)[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        before, after = (noisy - clean).pow(2).mean().item(), (model(noisy) - clean).pow(2).mean().item()
    assert after < 0.6 * before, (before, after)
    print(f"denoising ok: error {before:.2e} -> {after:.2e}")
    # train for 2 epochs on a tiny fake LOL folder, then run all three versions
    with tempfile.TemporaryDirectory() as root:
        def save(sub, name, t):
            os.makedirs(os.path.join(root, sub), exist_ok=True)
            Image.fromarray((t[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)).save(os.path.join(root, sub, name))
        for k in range(4):
            save("our485/low", f"{k}.png", scene(64, 96, k) + 0.01 * torch.randn(1, 3, 64, 96))
        for k in range(2):
            save("eval15/low", f"{k}.png", scene(61, 83, k))
            save("eval15/high", f"{k}.png", 4 * scene(61, 83, k))

        def run(args):
            r = subprocess.run([sys.executable, "-m"] + args, capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-2000:]
            print(r.stdout.strip().splitlines()[-1])

        out = os.path.join(root, "rdm")
        run(["rdm_phase.train_rdm", "--lol_dir", root, "--out_dir", out, "--epochs", "2", "--batch_size", "2", "--device", "cpu"])
        for clean_step, target in (("none", "old"), ("wavelet", "stable"), ("rdm", "stable")):
            run(["rdm_phase.inference", "--clean", clean_step, "--target", target, "--rdm_dir", out, "--device", "cpu",
                 "--input_dir", os.path.join(root, "eval15/low"), "--high_dir", os.path.join(root, "eval15/high"),
                 "--output_dir", os.path.join(root, "out_" + clean_step), "--save_clean_dir", os.path.join(root, "clean_" + clean_step)])
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
