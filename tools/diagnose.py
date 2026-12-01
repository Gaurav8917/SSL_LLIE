"""
Diagnostics for the brightness objective and for a trained checkpoint.

Two subcommands.

budget
------
    python tools/diagnose.py budget --low_dir .../low --high_dir .../high

Measures, in closed form, what the training objective can be worth.  For a
Retinex model whose output keeps the input chromaticity, R = chroma(I) * T, the
whole objective reduces to the choice of the brightness map T.  Setting
    T = HE(max_c I)         zeroes L_rec, L_Rm and the colour loss at once,
so that solution is the exact joint optimum of the three dominant loss terms.
Its PSNR is therefore a ceiling for the stated objective (not for a trained
network, which can leave the chroma(I) family -- which is exactly why trained
models score above it).

Measured on LOL eval15 (15 images):

    HE(max_c I), the paper's prior ............. 15.58 dB
    adaptive gamma, mean+std, 2 constants ...... 17.88 dB
    best per-image gamma  (1 number/image) ..... 19.12 dB
    best per-image tone curve (256/image) ...... 22.42 dB
    oracle per-pixel brightness ................ 22.76 dB
    oracle brightness + denoised chromaticity .. 25.04 dB

So the error budget splits roughly 7.2 dB brightness / 2.3 dB denoising, and
98.5% of the brightness headroom is a GLOBAL per-image tone curve -- spatial
adaptation is worth only 0.34 dB.

The catch, also measured here: the correct curve is not inferable from the
input.  The best correlation between the oracle gamma and any input statistic
is +0.51 (saturated fraction); a leave-one-out fit on it scores 17.36 dB, above
the histogram prior but far below the per-image oracle.  The reference's own mean brightness correlates -0.82.
Raw PSNR on LOL therefore partly measures how well a method's fixed brightness
prior matches the dataset's capture conventions.  Report evaluate.py's
brightness-invariant PSNRgain alongside it.

ckpt
----
    python tools/diagnose.py ckpt --checkpoint runs/<run>/last.pth

Prints the learned proximal step sizes.  In three-view mode the unrolled
gradient step descends towards the INPUT views while the loss scores against
the held-out view, so the two disagree; if softplus(step) has collapsed towards
zero the network has switched the unfolding off and is running as a plain CNN.
"""

import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# --------------------------------------------------------------------------- #
def _psnr(a, b):
    m = float(np.mean((np.clip(a, 0, 1) - b) ** 2))
    return 10 * np.log10(1.0 / m) if m > 0 else 99.0


def _he(x, bins=256):
    f = np.clip(x, 0, 1).ravel()
    i = np.round(f * (bins - 1)).astype(int)
    h = np.bincount(i, minlength=bins).astype(float)
    c = np.cumsum(h)
    cm = c[c > 0].min()
    lut = np.clip((c - cm) / max(c[-1] - cm, 1), 0, 1)
    return lut[i].reshape(x.shape)


def _gamma_for_mean(x, target_mean):
    lo, hi = 0.02, 2.0
    for _ in range(40):
        g = 0.5 * (lo + hi)
        if np.mean(np.clip(x, 1e-6, 1) ** g) < target_mean:
            hi = g
        else:
            lo = g
    return np.clip(x, 1e-6, 1) ** (0.5 * (lo + hi))


def budget(args):
    from scipy.ndimage import uniform_filter

    names = sorted(os.path.basename(p)
                   for p in glob.glob(os.path.join(args.low_dir, "*")))
    keys = ["he", "two", "gam", "curve", "oracle", "oracle_dn"]
    acc = {k: [] for k in keys}
    gammas, stats, fns = [], [], []

    for n in names:
        lo = np.asarray(Image.open(os.path.join(args.low_dir, n))
                        .convert("RGB"), dtype=float) / 255
        hp = os.path.join(args.high_dir, n)
        if not os.path.exists(hp):
            continue
        hi = np.asarray(Image.open(hp).convert("RGB"), dtype=float) / 255
        mx = np.clip(lo.max(2), 1e-6, 1)
        chroma = lo / mx[..., None]
        tgt = hi.max(2)

        def P(T, chroma=chroma, hi=hi):
            return _psnr(chroma * T[..., None], hi)

        acc["he"].append(P(_he(mx)))

        g2 = _gamma_for_mean(mx, 0.55)
        T2 = np.clip(0.55 + (g2 - g2.mean()) * (0.19 / max(g2.std(), 1e-6)), 0, 1)
        acc["two"].append(P(T2))

        gs = np.linspace(0.05, 1.0, 96)
        gb = float(max(gs, key=lambda g: P(mx ** g)))
        gammas.append(gb)
        acc["gam"].append(P(mx ** gb))

        idx = np.round(np.clip(mx, 0, 1) * 255).astype(int).ravel()
        s = np.bincount(idx, tgt.ravel(), 256)
        c = np.bincount(idx, minlength=256)
        lut = s / np.maximum(c, 1)
        for i in range(1, 256):
            if c[i] == 0:
                lut[i] = lut[i - 1]
        acc["curve"].append(P(lut[idx].reshape(mx.shape)))

        acc["oracle"].append(P(tgt))
        cd = np.stack([uniform_filter(chroma[..., k], 5) for k in range(3)], -1)
        acc["oracle_dn"].append(_psnr(cd * tgt[..., None], hi))

        stats.append(dict(mean=mx.mean(), p99=np.percentile(mx, 99),
                          sat=(mx > 0.5).mean(), std=mx.std()))
        fns.append((P, mx))

    print(f"\n{len(fns)} images from {args.low_dir}\n")
    print("Ceiling of R = chroma(I) x T for different brightness targets T")
    for k, lab in [("he", "HE(max_c I)                  paper prior"),
                   ("two", "adaptive gamma, mean+std     2 global constants"),
                   ("gam", "best per-image gamma         1 number / image"),
                   ("curve", "best per-image tone curve    256 numbers / image"),
                   ("oracle", "oracle per-pixel brightness  upper bound"),
                   ("oracle_dn", "oracle brightness + denoised chromaticity")]:
        print("  %-46s %6.2f dB" % (lab, float(np.mean(acc[k]))))

    g = np.array(gammas)
    print("\noracle gamma: mean %.2f  std %.2f  range %.2f-%.2f"
          % (g.mean(), g.std(), g.min(), g.max()))
    print("\nIs the right exponent inferable from the input?")
    best_k, best_c = None, 0.0
    for k in stats[0]:
        v = np.array([s[k] for s in stats])
        c = float(np.corrcoef(v, g)[0, 1])
        print("  corr(oracle gamma, %-5s) = %+.2f" % (k, c))
        if abs(c) > abs(best_c):
            best_k, best_c = k, c
    X = np.array([s[best_k] for s in stats])
    ps = []
    for i in range(len(fns)):
        m = np.ones(len(fns), bool)
        m[i] = False
        a, b = np.polyfit(X[m], g[m], 1)
        gp = float(np.clip(a * X[i] + b, 0.05, 1.0))
        P, mx = fns[i]
        ps.append(P(mx ** gp))
    print("  leave-one-out gamma predicted from '%s': %.2f dB  (HE: %.2f dB)"
          % (best_k, float(np.mean(ps)), float(np.mean(acc["he"]))))


def ckpt(args):
    import torch
    import torch.nn.functional as F

    payload = torch.load(args.checkpoint, map_location="cpu")
    state = payload.get("model", payload)
    print("epoch:", payload.get("epoch", "?"), " best_psnr:",
          payload.get("best_psnr", "?"))
    print("\nlearned proximal step sizes  softplus(raw):")
    any_small = False
    for k in sorted(state):
        if k.endswith("_raw"):
            v = float(F.softplus(state[k]))
            flag = "  <- collapsed" if v < 0.02 else ""
            any_small |= v < 0.02
            print("  %-28s %.4f%s" % (k, v, flag))
    if any_small:
        print("\nAt least one step size has collapsed: that stage's unrolled "
              "gradient step is switched off and the stage is acting as a "
              "plain CNN block.")


def colour(args):
    """Where does the colour cast come from, and which fix could work?

    Brightness is fixed to the oracle (T = max_c reference) so that only the
    chromaticity source varies.  Compares the plain input chromaticity with
    candidate corrections.  A candidate that does not beat 'raw' here cannot
    help the trained model, because the model's output chromaticity is the
    input's.
    """
    from scipy.ndimage import uniform_filter

    names = sorted(os.path.basename(p)
                   for p in glob.glob(os.path.join(args.low_dir, "*")))
    keys = ["raw", "denoise", "floor", "floor+denoise", "grayworld"]
    acc = {k: [] for k in keys}
    ref_mean, dark_green = [], []
    for n in names:
        hp = os.path.join(args.high_dir, n)
        if not os.path.exists(hp):
            continue
        lo = np.asarray(Image.open(os.path.join(args.low_dir, n))
                        .convert("RGB"), dtype=float) / 255
        hi = np.asarray(Image.open(hp).convert("RGB"), dtype=float) / 255
        T = hi.max(2)[..., None]
        ref_mean.append(hi.mean())

        def out(x, T=T, hi=hi):
            c = x / np.clip(x.max(2, keepdims=True), 1e-6, None)
            return _psnr(np.clip(c, 0, 1) * T, hi)

        def blur(x):
            return np.stack([uniform_filter(x[..., k], 5) for k in range(3)], -1)

        fl = np.percentile(lo.reshape(-1, 3), args.floor_pct, axis=0)
        lf = np.clip(lo - fl, 0, None) + 1e-3
        gw = lo * (lo.mean() / np.clip(lo.mean((0, 1)), 1e-6, None))
        acc["raw"].append(out(lo))
        acc["denoise"].append(out(blur(lo)))
        acc["floor"].append(out(lf))
        acc["floor+denoise"].append(out(blur(lf)))
        acc["grayworld"].append(out(gw))
        b = lo.mean(2)
        m = b < np.percentile(b, 30)
        v = lo[m].mean(0)
        dark_green.append(v[1] / v.sum())

    print(f"\n{len(ref_mean)} images; brightness fixed to the oracle, only "
          f"chromaticity varies (floor = p{args.floor_pct} per channel)")
    for k in keys:
        print("  %-14s %6.2f dB" % (k, float(np.mean(acc[k]))))
    r = np.array(ref_mean)
    print("\nreference mean brightness: mean %.2f  min %.2f  max %.2f  "
          "(fixed target 0.55 overshoots %d / %d images by > 0.15)"
          % (r.mean(), r.min(), r.max(), int((0.55 - r > 0.15).sum()), len(r)))
    print("dark-pixel green share of input: mean %.3f (neutral = 0.333)"
          % float(np.mean(dark_green)))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("budget", help="brightness-objective ceiling analysis")
    b.add_argument("--low_dir", required=True)
    b.add_argument("--high_dir", required=True)
    b.set_defaults(fn=budget)
    k = sub.add_parser("colour", help="colour-cast source / fix ceiling")
    k.add_argument("--low_dir", required=True)
    k.add_argument("--high_dir", required=True)
    k.add_argument("--floor_pct", type=float, default=2.0)
    k.set_defaults(fn=colour)
    c = sub.add_parser("ckpt", help="inspect a trained checkpoint")
    c.add_argument("--checkpoint", required=True)
    c.set_defaults(fn=ckpt)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
