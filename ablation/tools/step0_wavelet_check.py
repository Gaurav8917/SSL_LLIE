"""
Step 0 feasibility check for the wavelet ideas (no training).

Test A  wavelet L (property check, NOT a model test): db6 low-pass of max-RGB at level J.
        Reports the fraction of pixels where L < max-RGB (there I / L would exceed 1) for the baseline's
        learned L, the wavelet L and the envelope max(wavelet L, max-RGB) (zero by construction), and the
        baseline's real unclamped clipping (enhanced R > 1, any channel). The baseline's R is NOT I / L
        (R*L differs from I), so I / L is never used as the baseline's clipping.
Test B  detail-band denoising of the baseline's UNCLAMPED enhanced image, threshold
        = k * local_gain * sigma_in. Noise = MAD of the finest db6 diagonal band inside the darkest 10 %
        (and brightest 40 %) input pixels; edge retention = mean Sobel magnitude at the strongest 5 %
        input edges, after / before. Run at native resolution (long_side 0).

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
    s = long_side / max(w, h) if long_side > 0 else 1.0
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
    p.add_argument("--long_side", type=int, default=0, help="0 = native resolution")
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

    print("\nTest A: fraction of pixels where L < max-RGB (I/L would exceed 1 there)")
    print("      'enh>1' = baseline's real unclamped clipping (any channel of R > 1)")
    print(f"{'image':22s} {'meanIn':>6s} {'baseL<mx':>8s} {'enh>1':>6s} {'|RL-I|':>7s} "
          f"{'wav2<mx':>8s} {'wav3<mx':>8s} {'env<mx':>7s}")
    rows_b = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0][:20]
        img = load(path, args.long_side)
        with torch.no_grad():
            out = model(torch.from_numpy(img).permute(2, 0, 1)[None], inject_noise=False)
        enh_raw = out["enhanced"][0].permute(1, 2, 0).numpy()
        l_base = out["illum_low"][0, 0].numpy()
        recon = float(np.abs(enh_raw * l_base[..., None] - img).mean())
        mx = img.max(axis=2)
        w2, w3 = wavelet_lowpass(mx, 2), wavelet_lowpass(mx, 3)
        env = np.maximum(w3, mx)
        print(f"{name:22s} {img.mean():6.3f} {float((l_base < mx).mean()):8.3f} "
              f"{float((enh_raw > 1).any(2).mean()):6.3f} {recon:7.3f} "
              f"{float((w2 < mx).mean()):8.3f} {float((w3 < mx).mean()):8.3f} {float((env < mx).mean()):7.3f}")

        def g3(a):
            return np.repeat(np.clip(a, 0, 1)[..., None], 3, 2)
        strip = np.concatenate([img, g3(l_base), g3(w2), g3(w3), np.clip(enh_raw, 0, 1)], axis=1)
        Image.fromarray((strip * 255).round().astype(np.uint8)).save(
            os.path.join(args.output, f"{name}_A_strip.png"))

        # ---- Test B on the unclamped enhanced image
        lum_in = img.mean(2)
        gain = np.clip(enh_raw.mean(2) / np.maximum(lum_in, 1e-3), 1.0, 50.0).astype(np.float32)
        den_raw = denoise_detail(enh_raw, img, gain, args.k)
        dark = lum_in <= np.quantile(lum_in, 0.10)
        bright = lum_in >= np.quantile(lum_in, 0.60)
        edge_mask = sobel_mag(mx) >= np.quantile(sobel_mag(mx), 0.95)

        def sigma_in_mask(x, mask):
            _, (_, _, hh) = pywt.wavedec2(x.mean(2), WAVELET, mode="symmetric", level=1)
            m2 = mask[::2, ::2][: hh.shape[0], : hh.shape[1]]
            hh = hh[: m2.shape[0], : m2.shape[1]]
            return float(np.median(np.abs(hh[m2])) / 0.6745)

        se, sd = sobel_mag(enh_raw.mean(2)), sobel_mag(den_raw.mean(2))
        rows_b.append((name, sigma_in_mask(enh_raw, dark), sigma_in_mask(den_raw, dark),
                       sigma_in_mask(enh_raw, bright), sigma_in_mask(den_raw, bright),
                       float(sd[edge_mask].mean() / se[edge_mask].mean())))
        Image.fromarray((np.concatenate([np.clip(enh_raw, 0, 1), np.clip(den_raw, 0, 1)], 1) * 255)
                        .round().astype(np.uint8)).save(os.path.join(args.output, f"{name}_B_strip.png"))

    print(f"\nTest B: k={args.k}. sigma = MAD of the finest db6 diagonal band of the enhanced luminance")
    print(f"{'image':22s} {'dark before':>11s} {'dark after':>10s} {'bright before':>13s} "
          f"{'bright after':>12s} {'edge kept':>9s}")
    for r in rows_b:
        print(f"{r[0]:22s} {r[1]:11.4f} {r[2]:10.4f} {r[3]:13.4f} {r[4]:12.4f} {r[5]:9.3f}")


if __name__ == "__main__":
    main()
