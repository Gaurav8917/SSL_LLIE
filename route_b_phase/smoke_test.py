"""CPU smoke test on synthetic images (no dataset needed):  python -m route_b_phase.smoke_test
Checks the facts the design relies on, then runs a 1-epoch training on a tiny fake LOL folder."""
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

from .balance import set_w4, set_w5, set_w_consistency
from .config import Config
from .losses import loss_consistency, luma, match_exposure, total_loss
from .model import Phase6Net
from .prep import channel_noise_sigma
from .views import bright_copy, noisy_copy


def fake_images(n=4, size=64, seed=0):
    """Dark synthetic images: smooth gradients + a bright patch + a little noise."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    out = []
    for i in range(n):
        base = 0.03 + 0.12 * (0.5 + 0.5 * torch.sin(3 * xx + i) * torch.cos(2 * yy))
        img = torch.stack([base * (1.0 + 0.2 * c) for c in range(3)])
        img[:, size // 4: size // 2, size // 4: size // 2] += 0.15
        img = img + 0.01 * torch.randn(img.shape, generator=g)
        out.append(img.clamp(0, 1))
    return torch.stack(out)


def main():
    torch.manual_seed(0)
    cfg = Config()
    imgs = fake_images()
    # 1. views: shape, range, noise strength, brightness gain
    gen = torch.Generator().manual_seed(1)
    n, b = noisy_copy(imgs, cfg, gen), bright_copy(imgs, cfg, gen)
    assert n.shape == imgs.shape and b.shape == imgs.shape
    assert 0.0 <= n.min() and n.max() <= 1.0
    ratio = (b / imgs.clamp_min(1e-6)).flatten(1)
    g = ratio.median(dim=1).values
    assert (g >= cfg.bright_g_min - 1e-4).all() and (g <= cfg.bright_g_max + 1e-4).all(), g
    assert (ratio.std(dim=1) < 1e-3).all(), "gain must be one number per image"
    assert (channel_noise_sigma(n) > channel_noise_sigma(imgs)).all(), "extra noise must raise the noise estimate"
    print("views ok: gain per image", [round(float(x), 3) for x in g])
    # 2. match_exposure: mean luma equals the reference's
    R_ref = torch.rand(4, 3, 16, 16) * 0.5
    R = torch.rand(4, 3, 16, 16)
    m = match_exposure(R, R_ref)
    assert torch.allclose(luma(m).mean(dim=(1, 2, 3)), luma(R_ref).mean(dim=(1, 2, 3)), atol=1e-5)
    assert loss_consistency(R_ref * 3.0, R_ref).item() < 1e-6, "pure exposure change must cost nothing"
    print("match_exposure ok")
    # 3. fresh network returns exactly R_start on I, noisy copy, bright copy
    model = Phase6Net(cfg)
    for name, x in (("I", imgs), ("noisy", n), ("bright", b)):
        out = model(x)
        assert torch.equal(out["R"], out["R_start"]), name
    print("fresh net == R_start on all three inputs")
    # 4. balance: all four weights set and positive
    set_w4(imgs, cfg, verbose=False)
    set_w5(imgs, cfg, verbose=False)
    set_w_consistency(imgs, cfg)
    assert min(cfg.w4, cfg.w5, cfg.w_noise, cfg.w_bright) > 0
    # 5. gradients: the target gets none, the altered pass trains the network, L1..L5 stay on the main pass
    model.zero_grad()
    out, out_n, out_b = model(imgs), model(n), model(b)
    terms = total_loss(out, imgs, cfg, out_n, out_b)
    assert {"L1", "L2", "L3", "L4", "L5", "LN", "LB"} <= set(terms)
    R_ref = out["R"].detach()
    assert not R_ref.requires_grad
    only = loss_consistency(out_n["R"], R_ref)
    gmain = torch.autograd.grad(only, out["R"], allow_unused=True)[0]
    assert gmain is None, "the noise rule must send no gradient into the main pass"
    terms["L_total"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    print("gradients ok; terms:", {k: round(float(v.detach()), 4) for k, v in terms.items()})
    # 6. one training epoch on a tiny fake LOL folder
    with tempfile.TemporaryDirectory() as root:
        for sub in ("our485/low", "eval15/low", "eval15/high"):
            os.makedirs(os.path.join(root, sub))
        for i, im in enumerate(fake_images(4, 64, 3)):
            arr = (im.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(root, "our485/low", f"{i}.png"))
        for name in ("493.png", "1.png"):
            arr = (fake_images(1, 64, 5)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(root, "eval15/low", name))
            Image.fromarray(np.clip(arr * 4, 0, 255).astype(np.uint8)).save(os.path.join(root, "eval15/high", name))
        outd = os.path.join(root, "run")
        r = subprocess.run([sys.executable, "-m", "route_b_phase.train", "--lol_dir", root, "--out_dir", outd, "--epochs", "1",
                            "--batch_size", "2", "--patch_size", "64", "--num_workers", "0", "--device", "cpu", "--panel_every", "1"],
                           capture_output=True, text=True)
        print(r.stdout[-900:])
        assert r.returncode == 0, r.stderr[-1500:]
        assert os.path.exists(os.path.join(outd, "best_eval15.pth")) and os.path.exists(os.path.join(outd, "last.pth"))
        line = open(os.path.join(outd, "train_log.txt")).read()
        assert "LN=" in line and "LB=" in line, line
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
