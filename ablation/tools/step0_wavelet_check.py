"""
Step 0 feasibility check for the wavelet ideas (no training).

Test A  wavelet L : low-pass of max-RGB (db6, level J) as an analytic illumination.
        Compared with the baseline's learned L on: correlation, clipped fraction of
        R = I / L (any channel > 1), and the error against max-RGB at strong edges (halo proxy).
Test B  detail-band denoising : soft-threshold the db6 detail bands of the baseline's enhanced
        image, threshold = k * local_gain * sigma_in (sigma_in from the input's finest diagonal band).
        Compared on: noise sigma in the darkest input regions, and texture kept in bright regions.

Usage (CPU is fine):
  python tools/step0_wavelet_check.py --checkpoint ../basepaper/seed42_run/best.pth \
      --input <image folder or file> --output step0_out [--long_side 512]
"""
import argparse
import os
import sys

import numpy as np
import pywt
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config  # noqa: E402
from s2unet.model import S2UNet  # noqa: E402
from s2unet.utils import load_checkpoint, set_seed  # noqa: E402

WAVELET = "db6"
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def load(path, long_side):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = long_side / max(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0  # H,W,3


def wavelet_lowpass(x, level):
    """Keep only the level-`level` approximation of a 2-D array, reconstruct to full size."""
    coeffs = pywt.wavedec2(x, WAVELET, mode="symmetric", level=level)
    coeffs = [coeffs[0]] + [tuple(np.zeros_like(c) for c in d) for d in coeffs[1:]]
    return pywt.waverec2(coeffs, WAVELET, mode="symmetric")[: x.shape[0], : x.shape[1]]


def soft(c, t):
    return np.sign(c) * np.maximum(np.abs(c) - t, 0.0)


def sobel_mag(x):
    t = torch.from_numpy(x)[None, None]
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)[None, None]
    gx = F.conv2d(F.pad(t, (1, 1, 1, 1), mode="replicate"), kx)
    gy = F.conv2d(F.pad(t, (1, 1, 1, 1), mode="replicate"), kx.transpose(2, 3))
    return torch.sqrt(gx ** 2 + gy ** 2)[0, 0].numpy()


def highpass(x, sigma=2.0):
    t = torch.from_numpy(x)[None, None]
    r = int(3 * sigma)
    g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())
    pad = F.pad(t, (r, r, r, r), mode="replicate")
    blur = F.conv2d(F.conv2d(pad, g.view(1, 1, 1, -1)), g.view(1, 1, -1, 1))
    return (t - blur)[0, 0].numpy()


def denoise_detail(out, inp, gain, k, level=2):
    """Soft-threshold db6 detail bands of `out` (H,W,3); threshold = k * gain * sigma_in."""
    h, w, _ = out.shape
    res = np.zeros_like(out)
    for c in range(3):
        # input noise level: MAD of the finest diagonal band
        _, (_, _, hh) = pywt.wavedec2(inp[..., c], WAVELET, mode="symmetric", level=1)
        sigma = np.median(np.abs(hh)) / 0.6745
        coeffs = pywt.wavedec2(out[..., c], WAVELET, mode="symmetric", level=level)
        new = [coeffs[0]]
        for bands in coeffs[1:]:
            shape = bands[0].shape
            g = F.interpolate(torch.from_numpy(gain)[None, None], size=shape,
                              mode="bilinear", align_corners=False)[0, 0].numpy()
            new.append(tuple(soft(b, k * g * sigma) for b in bands))
        res[..., c] = pywt.waverec2(new, WAVELET, mode="symmetric")[:h, :w]
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="step0_out")
    p.add_argument("--long_side", type=int, default=512)
    p.add_argument("--k", type=float, default=1.0, help="threshold scale for Test B")
    p.add_argument("--floor", type=float, default=0.05, help="lower bound on L used for R = I / L")
    args = p.parse_args()

    cfg = get_config()
    set_seed(cfg.train.seed)
    model = S2UNet(cfg)
    load_checkpoint(args.checkpoint, model, map_location="cpu")
    model.eval()
    print("parameters:", sum(p.numel() for p in model.parameters()))

    paths = [args.input] if os.path.isfile(args.input) else sorted(
        os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith(EXTS))
    os.makedirs(args.output, exist_ok=True)

    print("\nTest A: illumination. clip = fraction of pixels where I/L has any channel > 1")
    print("halo = mean |L - maxRGB| on the strongest 5% edges (lower = tighter)")
    print(f"{'image':26s} {'L':10s} {'corrWithBase':>12s} {'clip':>7s} {'halo':>7s}")
    rows_b = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0][:24]
        img = load(path, args.long_side)
        with torch.no_grad():
            out = model(torch.from_numpy(img).permute(2, 0, 1)[None], inject_noise=False)
        enh = torch.clamp(out["enhanced"][0], 0, 1).permute(1, 2, 0).numpy()
        l_base = out["illum_low"][0, 0].numpy()
        mx = img.max(axis=2)
        edge = sobel_mag(mx)
        strong = edge >= np.quantile(edge, 0.95)

        def stats(L, tag):
            Lc = np.maximum(L, args.floor)
            clip = float(((img / Lc[..., None]) > 1.0).any(axis=2).mean())
            halo = float(np.abs(L - mx)[strong].mean())
            corr = float(np.corrcoef(L.ravel(), l_base.ravel())[0, 1])
            print(f"{name:26s} {tag:10s} {corr:12.3f} {clip:7.3f} {halo:7.3f}")
            return Lc

        stats(l_base, "baseline")
        stats(mx, "maxRGB")
        Ls = {}
        for lev in (2, 3):
            Ls[lev] = wavelet_lowpass(mx, lev)
            stats(Ls[lev], f"wavelet{lev}")

        # save a strip: input | baseline L | wavelet L2 | wavelet L3 | R from wavelet L3
        def g3(a):
            return np.repeat(np.clip(a, 0, 1)[..., None], 3, 2)
        r3 = np.clip(img / np.maximum(Ls[3], args.floor)[..., None], 0, 1)
        strip = np.concatenate([img, g3(l_base), g3(Ls[2]), g3(Ls[3]), r3, enh], axis=1)
        Image.fromarray((strip * 255).round().astype(np.uint8)).save(
            os.path.join(args.output, f"{name}_A_strip.png"))

        # Test B on the baseline's enhanced output (unclamped result is not exposed; use clamped)
        gain = np.clip(enh.mean(2) / np.maximum(img.mean(2), 1e-3), 1.0, 50.0).astype(np.float32)
        den = np.clip(denoise_detail(enh, img, gain, args.k), 0, 1)
        lum_in = img.mean(2)
        dark = lum_in <= np.quantile(lum_in, 0.10)
        bright = lum_in >= np.quantile(lum_in, 0.60)
        hp_e, hp_d = highpass(enh.mean(2)), highpass(den.mean(2))
        mse = float(((den - enh) ** 2).mean())
        rows_b.append((name, hp_e[dark].std(), hp_d[dark].std(), hp_e[bright].std(),
                       hp_d[bright].std(), 10 * np.log10(1 / max(mse, 1e-12))))
        strip_b = np.concatenate([enh, den], axis=1)
        Image.fromarray((strip_b * 255).round().astype(np.uint8)).save(
            os.path.join(args.output, f"{name}_B_strip.png"))

    print(f"\nTest B: soft-threshold of detail bands, k={args.k}")
    print("dark/bright = std of the high-pass image in the darkest 10% / brightest 40% input pixels")
    print(f"{'image':26s} {'darkBefore':>10s} {'darkAfter':>10s} {'brightBefore':>12s} "
          f"{'brightAfter':>11s} {'PSNR(b,a)':>9s}")
    for r in rows_b:
        print(f"{r[0]:26s} {r[1]:10.4f} {r[2]:10.4f} {r[3]:12.4f} {r[4]:11.4f} {r[5]:9.2f}")


if __name__ == "__main__":
    main()
