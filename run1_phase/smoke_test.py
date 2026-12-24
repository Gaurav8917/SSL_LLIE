"""CPU test on synthetic images, no dataset needed:  python -m run1_phase.smoke_test"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

from .clean import clean_input, haar_merge, haar_split
from .config import Config
from .data import CleanedLowLightDataset, load_image
from .model import Phase6Net
from .prep import build_start
from .target import set_c, target_samples


def clean_scene(h, w, k=0):
    """A dark scene without noise: smooth light, one bright box, different colours."""
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    base = 0.05 + 0.10 * (0.5 + 0.5 * torch.sin(4 * xx + k) * torch.cos(3 * yy))
    img = torch.stack([base, 0.8 * base, 0.6 * base])
    img[:, h // 4:h // 2, w // 4:w // 2] += 0.15
    return img.unsqueeze(0)


def main():
    torch.manual_seed(0)
    cfg = Config()
    # 1. the wavelet is exactly invertible, and cleaning lowers the noise at any image size
    x = torch.rand(2, 1, 16, 20)
    assert torch.allclose(haar_merge(*haar_split(x)), x, atol=1e-6)
    for size in ((64, 96), (61, 83)):
        s = clean_scene(*size)
        noisy = (s + 0.02 * torch.randn_like(s)).clamp(0, 1)
        J = clean_input(noisy, cfg)
        assert J.shape == s.shape and J.min() >= 0 and J.max() <= 1
        before, after = (noisy - s).pow(2).mean().item(), (J - s).pow(2).mean().item()
        assert after < 0.6 * before, (before, after)
        assert abs(J.mean() - noisy.mean()).item() < 1e-3, "cleaning must not change the brightness"
    print(f"cleaning ok: error to the noise-free image {before:.2e} -> {after:.2e}")
    # 2. the target needs c; it reacts less than the old formula when the photo gets darker
    try:
        build_start(J, cfg)
        raise AssertionError("build_start must refuse to run without c")
    except ValueError:
        pass
    imgs = [clean_scene(64, 96, k) for k in range(3)]
    set_c([target_samples(i, cfg) for i in imgs], cfg)
    old_drift = abs(target_samples(imgs[0], cfg)[1] - target_samples(0.5 * imgs[0], cfg)[1])
    new_drift = (build_start(imgs[0], cfg)["F"].mean() - build_start(0.5 * imgs[0], cfg)["F"].mean()).abs().item()
    assert new_drift < 0.5 * old_drift, (old_drift, new_drift)
    print(f"target ok: mean F moves by {new_drift:.4f} for a half-bright photo (old formula {old_drift:.4f})")
    # 3. an untrained network returns exactly R_start
    out = Phase6Net(cfg)(imgs[0])
    assert torch.equal(out["R"], out["R_start"])
    print("untrained network == R_start")
    # 4. train 2 epochs on a tiny fake LOL folder, then run inference from the saved checkpoint
    with tempfile.TemporaryDirectory() as root:
        def save(sub, name, t):
            os.makedirs(os.path.join(root, sub), exist_ok=True)
            Image.fromarray((t[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)).save(os.path.join(root, sub, name))
        for k in range(4):
            s = clean_scene(64, 96, k)
            save("our485/low", f"{k}.png", s + 0.01 * torch.randn_like(s))
        for k, name in enumerate(("493.png", "1.png")):
            save("eval15/low", name, clean_scene(64, 96, k))
            save("eval15/high", name, 4 * clean_scene(64, 96, k))
        low = os.path.join(root, "our485/low")
        cleaned, raw = CleanedLowLightDataset(low, cfg, 64), CleanedLowLightDataset(low, cfg, 64, clean_train=False)
        assert len(cleaned) == 4 and len(raw) == 4
        assert torch.equal(raw[0]["low"], load_image(os.path.join(low, raw.names[0]), 64))      # untouched input
        assert not torch.equal(raw[0]["low"], cleaned[0]["low"])
        assert all(torch.equal(a[0], b[0]) for a, b in zip(raw.target_stats, cleaned.target_stats))   # same c either way
        raw_run = os.path.join(root, "run_raw")
        r = subprocess.run([sys.executable, "-m", "run1_phase.train", "--lol_dir", root, "--out_dir", raw_run, "--epochs", "1", "--batch_size", "2",
                            "--patch_size", "64", "--device", "cpu", "--train_on_raw"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "ORIGINAL dark images" in r.stdout and json.load(open(os.path.join(raw_run, "config.json")))["args"]["train_on_raw"]
        print("train_on_raw ok")
        run = os.path.join(root, "run")
        for cmd in (["run1_phase.train", "--lol_dir", root, "--out_dir", run, "--epochs", "2", "--batch_size", "2", "--patch_size", "64", "--panel_every", "1", "--device", "cpu"],
                    ["run1_phase.inference", "--checkpoint", os.path.join(run, "last.pth"), "--input_dir", os.path.join(root, "eval15/low"),
                     "--high_dir", os.path.join(root, "eval15/high"), "--output_dir", os.path.join(root, "out"), "--device", "cpu"]):
            r = subprocess.run([sys.executable, "-m"] + cmd, capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-2000:]
            print(r.stdout.strip().splitlines()[-1])
        assert json.load(open(os.path.join(run, "config.json")))["phase6"]["c_target"] is not None
        assert len(os.listdir(os.path.join(root, "out"))) == 2
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
