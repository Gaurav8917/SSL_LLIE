"""No training. Shows what the HMRF rule marks as structure on real images (reference-free; nothing is chosen from it).
  python -m hidden_markov_rule_version.diag_hmm --low_dir .../eval15/low [--target arctan] [--save_dir out]
Per image: share of pixels with P(structure) > 0.5, per-image pi and mu, and the overlap with the old mask M (gradient of luma(R_start) > tau).
With --save_dir it writes a panel per image: R_start | P(structure) | old mask M."""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from .config import Phase6Config
from .hmm import hmm_structure_posterior
from .prep import build_start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low_dir", required=True)
    p.add_argument("--target", default="arctan")
    p.add_argument("--save_dir", default=None)
    a = p.parse_args()
    cfg = Phase6Config(target=a.target)
    if a.save_dir:
        os.makedirs(a.save_dir, exist_ok=True)
    for name in sorted(os.listdir(a.low_dir)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            continue
        x = torch.from_numpy(np.asarray(Image.open(os.path.join(a.low_dir, name)).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        st = build_start(x, cfg)
        Y = 0.299 * st["R_start"][:, :1] + 0.587 * st["R_start"][:, 1:2] + 0.114 * st["R_start"][:, 2:3]
        s = cfg.r_smooth_c * st["sigma"].view(-1, 1, 1, 1) * st["F"] / st["L0"].clamp_min(cfg.eps_div) / cfg.r_smooth_c
        q, par = hmm_structure_posterior(Y, s.clamp_min(1e-6), cfg.hmm_beta, cfg.hmm_iters, cfg.hmm_em_iters, cfg.hmm_ratio_min)
        gx = (Y[..., :, 1:] - Y[..., :, :-1]).abs()
        tau = cfg.r_smooth_c * s
        M = torch.zeros_like(Y)
        M[..., :, 1:] = (gx > 0.5 * (tau[..., :, 1:] + tau[..., :, :-1])).float()
        hq = q > 0.5
        both = (hq & (M > 0)).float().sum()
        print(f"{name}: structure share HMRF {float(hq.float().mean()):.3f} | old mask {float(M.mean()):.3f} | overlap/old {float(both / M.sum().clamp_min(1)):.3f} "
              f"| pi {float(par['pi'][0]):.3f} mu {float(par['mu'][0]):.1f}")
        if a.save_dir:
            cols = [st["R_start"][0].clamp(0, 1), q[0].repeat(3, 1, 1), M[0].repeat(3, 1, 1)]
            img = (torch.cat(cols, dim=2).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
            Image.fromarray(img).save(os.path.join(a.save_dir, os.path.splitext(name)[0] + "_hmm.png"))


if __name__ == "__main__":
    main()
