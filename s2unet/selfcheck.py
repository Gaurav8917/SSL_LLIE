"""
Self-checks for the GAP modules.  Run from the folder that contains config.py:

    python -m s2unet.selfcheck

Every check must print PASS.  They cover the properties the GAP code relies on
and that earlier versions got wrong:
  1. n2n_sample3 picks the right pixel of the right channel (layout test);
  2. the three views of a cell are distinct pixels;
  3. LEAK TEST: changing the TARGET pixels does not change any stage output;
  4. test-time forward() is full-resolution in every mode;
  5. the noise-estimator NLL has its optimum at the true noise level;
  6. one training step runs and all new loss terms are finite.
"""

import copy

import torch

from .checkerboard import n2n_sample3, n2n_subsample
from .losses import S2UNetLoss
from .model import S2UNet
from .noise_estimator import NoiseEstimator, gaussian_nll


def _report(name, ok, extra=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")
    return ok


def _cfg(**degradation_flags):
    from config import get_config
    cfg = get_config()
    for k, v in degradation_flags.items():
        setattr(cfg.degradation, k, v)
    return cfg


def run() -> bool:
    ok = True
    torch.manual_seed(0)

    # 1 + 2: layout and distinctness ---------------------------------------- #
    x = torch.zeros(1, 3, 4, 6)
    for c in range(3):
        for i in range(4):
            for j in range(6):
                x[0, c, i, j] = c * 1000 + i * 10 + j
    (v0, v1, v2), order = n2n_sample3(x)
    layout = True
    for k, v in enumerate((v0, v1, v2)):
        for y in range(2):
            for xx in range(3):
                cell = int(order[0, k, y, xx])
                i, j = cell // 2, cell % 2
                for c in range(3):
                    expect = c * 1000 + (2 * y + i) * 10 + (2 * xx + j)
                    layout &= float(v[0, c, y, xx]) == expect
    ok &= _report("view layout (channel-major pixel_unshuffle)", layout)
    ok &= _report("three views use distinct pixels",
                  bool(((order[:, 0] != order[:, 1]) &
                        (order[:, 0] != order[:, 2]) &
                        (order[:, 1] != order[:, 2])).all()))
    ok &= _report("n2n_subsample matches sampled views",
                  torch.equal(n2n_subsample(x, order, 2), v2))

    # 3: leak test ----------------------------------------------------------- #
    cfg = _cfg(use_checkerboard=True, use_noise_estimator=True)
    model = S2UNet(cfg).train()
    img = torch.rand(2, 3, 32, 32) * 0.3
    torch.manual_seed(1)
    out_a = model(img)
    order = out_a["n2n_order"]
    # Perturb exactly the target pixels of the original image.
    mask = torch.zeros_like(img)
    for b in range(2):
        for y in range(16):
            for xx in range(16):
                cell = int(order[b, 2, y, xx])
                mask[b, :, 2 * y + cell // 2, 2 * xx + cell % 2] = 1.0
    img_b = img + mask * 0.5
    torch.manual_seed(1)                      # same sampling order
    out_b = model(img_b)
    same_order = torch.equal(out_a["n2n_order"], out_b["n2n_order"])
    leak_free = all(torch.allclose(a, b, atol=1e-6) for a, b in
                    zip(out_a["r_stages"] + out_a["l_l_stages"] + out_a["l_n_stages"]
                        + [out_a["logvar_l"], out_a["logvar_n"]],
                        out_b["r_stages"] + out_b["l_l_stages"] + out_b["l_n_stages"]
                        + [out_b["logvar_l"], out_b["logvar_n"]]))
    target_moved = not torch.allclose(out_a["tgt_l"], out_b["tgt_l"])
    ok &= _report("LEAK TEST: target pixels do not influence predictions",
                  same_order and leak_free and target_moved)

    # 3b: leak test in the gamma-views hybrid ------------------------------- #
    cfg = _cfg(use_checkerboard=True, use_gamma_views=True,
               use_noise_estimator=True)
    model = S2UNet(cfg).train()
    torch.manual_seed(1)
    a = model(img)
    order = a["n2n_order"]
    mask = torch.zeros_like(img)
    for b in range(img.shape[0]):
        for y in range(img.shape[2] // 2):
            for xx in range(img.shape[3] // 2):
                cell = int(order[b, 2, y, xx])
                mask[b, :, 2 * y + cell // 2, 2 * xx + cell % 2] = 1.0
    torch.manual_seed(1)
    bb = model(img + mask * 0.5)
    ok &= _report("LEAK TEST (gamma-views hybrid)",
                  torch.equal(a["n2n_order"], bb["n2n_order"])
                  and all(torch.allclose(x, y, atol=1e-6) for x, y in
                          zip(a["r_stages"], bb["r_stages"]))
                  and not torch.allclose(a["tgt_n"], bb["tgt_n"]))
    ok &= _report("gamma-views branches differ in brightness",
                  not torch.allclose(a["i_l"], a["i_n"])
                  and not torch.allclose(a["tgt_l"], a["tgt_n"]))

    # 3c: adaptive brightness target ----------------------------------------- #
    from .losses import adaptive_gamma_target
    z = torch.rand(3, 1, 32, 32) * torch.tensor([0.05, 0.2, 0.6]).view(3, 1, 1, 1)
    t = adaptive_gamma_target(z, 0.5)
    ok &= _report("adaptive target hits the requested mean",
                  bool((t.mean(dim=(1, 2, 3)) - 0.5).abs().max() < 0.02),
                  "(means %s)" % [round(float(v), 3)
                                  for v in t.mean(dim=(1, 2, 3))])
    t2 = adaptive_gamma_target(z, 0.55, 0.19)
    ok &= _report("adaptive target hits the requested std",
                  bool((t2.std(dim=(1, 2, 3)) - 0.19).abs().max() < 0.03),
                  "(stds %s, mean-only gives %s)"
                  % ([round(float(v), 3) for v in t2.std(dim=(1, 2, 3))],
                     [round(float(v), 3) for v in t.std(dim=(1, 2, 3))]))

    # 3d: noise weights are bounded ------------------------------------------ #
    from .noise_estimator import inverse_variance_weights
    lv = torch.randn(1, 3, 16, 16) * 4.0
    w = inverse_variance_weights(lv, 4.0)
    ok &= _report("inverse-variance weights clipped",
                  bool(w.max() <= 4.01 and w.min() >= 0.249),
                  "(min %.2f max %.2f)" % (w.min(), w.max()))

    # 4: test-time path ------------------------------------------------------ #
    for flags in ({}, {"use_checkerboard": True},
                  {"use_checkerboard": True, "use_gamma_views": True}):
        m = S2UNet(_cfg(**flags)).eval()
        z = torch.rand(1, 3, 33, 35) * 0.3
        e = m.enhance(z)
        f = m.forward(z, inject_noise=False)["enhanced"]
        ok &= _report(f"test path full-res/odd size {flags or 'baseline'}",
                      e.shape == z.shape and f.shape == z.shape)

    # 5: NLL optimum --------------------------------------------------------- #
    sigma = 0.02
    res = torch.randn(200000) * sigma
    lv = torch.linspace(-14, 2, 1601)
    nll = torch.stack([gaussian_nll(res, l.expand_as(res)) for l in lv[::40]])
    best = lv[::40][nll.argmin()].item()
    true_lv = 2 * torch.log(torch.tensor(sigma)).item()
    ok &= _report("NLL optimum at true noise variance", abs(best - true_lv) < 0.3,
                  f"(argmin {best:.2f}, true {true_lv:.2f})")
    est = NoiseEstimator()
    ok &= _report("estimator output within bounds",
                  bool((est(torch.rand(1, 3, 8, 8)).abs() <= 14.0).all()))

    # 6: one training step --------------------------------------------------- #
    for flags in ({"use_checkerboard": True},
                  {"use_checkerboard": True, "use_noise_estimator": True},
                  {"use_checkerboard": True, "use_gamma_views": True,
                   "use_noise_estimator": True}):
        c = _cfg(**flags)
        c.loss.colour_weight = 0.01
        c.loss.cast_weight = 1.0
        c.loss.chroma_tv_weight = 0.1
        c.loss.brightness_target = "adagamma"
        m = S2UNet(c).train()
        crit = S2UNetLoss(c)
        opt = torch.optim.AdamW(m.parameters(), 1e-3)
        t = crit(m(torch.rand(2, 3, 32, 32) * 0.3))
        t["L_total"].backward()
        opt.step()
        finite = all(torch.isfinite(v).all() for v in t.values())
        ok &= _report(f"training step finite {flags}", finite,
                      f"L_total={t['L_total'].item():.4f} "
                      f"L_cast={t['L_cast'].item():.4f} L_ctv={t['L_ctv'].item():.4f} "
                      f"L_n2n={t['L_n2n'].item():.4f} L_nw={t['L_nw'].item():.4f}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
