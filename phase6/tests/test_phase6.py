"""Checks of the agreed Phase 6 design. Run from the repo root:  python -m phase6.tests.test_phase6"""
import math
import os
import tempfile

import numpy as np
import torch

from phase5.filters import bilateral as bilateral_phase5
from phase6.balance import set_w4, term_gradient_norms
from phase6.config import Phase6Config
from phase6.losses import loss_anchor, loss_L_smooth, loss_R_smooth, loss_rec, raw_terms, total_loss
from phase6.model import Phase6Net, add_cored_detail, add_cored_luma_detail, color_balance, gaussian_blur, luma_bt601, project_st
from phase6.prep import bilateral_map, build_start, immerkaer_sigma, max_rgb

torch.manual_seed(0)
CFG = Phase6Config()


def toy_map(sig=0.0, h=96, w=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = torch.full((h, w), 0.03)
    c[:, 40:] = 0.15
    c[64:, :] = c[64:, :] * 0.5 + 0.02
    c[60:80, 60:80] = 0.4
    return (c + sig * torch.randn(h, w, generator=g)).clamp(0, 1)[None, None]


def dark_image(b=2, h=48, w=64, sig=0.006, seed=1):
    g = torch.Generator().manual_seed(seed)
    base = toy_map(0.0, h, w)[0, 0]
    col = torch.tensor([1.0, 0.8, 0.6]).view(3, 1, 1)
    x = (base.unsqueeze(0) * col).unsqueeze(0).repeat(b, 1, 1, 1)
    return (x + sig * torch.randn(x.shape, generator=g)).clamp(0, 1)


def test_noise_estimate_uses_max_rgb_only_and_is_right():
    for s in (0.005, 0.01, 0.02):
        est = float(immerkaer_sigma(toy_map(s)))
        assert abs(est - s) / s < 0.15, (s, est)
    assert float(immerkaer_sigma(toy_map(0.0))) < 5e-4          # edges alone give almost nothing
    for bad in (torch.rand(1, 3, 16, 16), torch.rand(16, 16)):   # three RGB channels / wrong rank are refused
        try:
            immerkaer_sigma(bad)
        except ValueError:
            continue
        raise AssertionError("immerkaer_sigma must refuse anything but a (B,1,H,W) map")
    x = dark_image(1)
    assert torch.allclose(build_start(x, CFG)["sigma"], immerkaer_sigma(max_rgb(x)))   # the pipeline uses the max-RGB map


def test_bilateral_same_scale_and_matches_phase5():
    x = toy_map(0.01)
    a = bilateral_map(x, 3, 2.0, torch.tensor([0.03]))
    b = bilateral_phase5(x, 3, 2.0, 0.03)
    assert torch.allclose(a, b, atol=1e-6)
    c = 0.5                                                      # intensity scale: filtering c*x with c*sigma_r equals c*filtering x
    assert torch.allclose(bilateral_map(c * x, 3, 2.0, torch.tensor([c * 0.03])), c * a, atol=1e-6)
    two = bilateral_map(torch.cat([x, x]), 3, 2.0, torch.tensor([0.005, 0.2]))
    assert not torch.allclose(two[0], two[1])                    # per-image sigma_r really is per image
    st = build_start(dark_image(2), CFG)                         # sigma_r = 4 * sigma_hat, and L_s is the filter of exactly L0 with it
    assert torch.allclose(st["sigma_r"], (CFG.sigma_k * st["sigma"]).clamp_min(CFG.sigma_r_min))
    assert torch.allclose(st["L_s"], bilateral_map(st["L0"], CFG.bil_radius, CFG.bil_sigma_s, st["sigma_r"]))


def test_no_synthetic_noise_and_deterministic():
    x = dark_image(2)
    a, b = build_start(x, CFG), build_start(x, CFG)
    assert all(torch.equal(a[k], b[k]) for k in ("L0", "L_s", "F", "R_start", "L_start"))
    net = Phase6Net(CFG).eval()
    with torch.no_grad():
        assert torch.equal(net(x)["R"], net(x)["R"])             # no random draw anywhere in the forward pass
    assert torch.equal(a["L0"], x.max(1, keepdim=True)[0])        # the start sees the input unchanged


def test_start_state_is_exact_and_anchored_where_defined():
    x = dark_image(2)
    st = build_start(x, CFG)
    ok = (st["L0"] / st["F"].clamp_min(CFG.eps_div) <= 1.0) & (st["F"] > CFG.eps_div) & (st["L0"] > CFG.eps_div)
    assert ok.float().mean() > 0.9
    rec = (st["R_start"] * st["L_start"] - x).abs().amax(1, keepdim=True)
    assert rec[ok].max() < 1e-5
    mx = st["R_start"].max(1, keepdim=True)[0]
    assert (mx - st["F"]).abs()[ok].max() < 1e-5                 # max channel of R_start is F(L_s): the anchor holds at the start
    assert st["R_start"].min() >= 0 and st["R_start"].max() <= 1 and st["L_start"].min() >= 0 and st["L_start"].max() <= 1
    assert 0.0 <= float(st["start_exact_fraction"]) <= 1.0


def test_epsilon_division_is_stable():
    x = dark_image(2)
    x[0, :, 0:4, 0:4] = 0.0                                     # black block: L0 = 0
    x[1, :, 5:9, 5:9] = 1.0                                     # white block
    x[1, 0, 20, 20], x[1, 1, 20, 20], x[1, 2, 20, 20] = 1e-6, 0.0, 0.0   # L0 below eps_div
    net = Phase6Net(CFG)
    out = net(x)
    for k in ("R_start", "L_start", "F", "R0", "R", "L", "L_s"):
        assert torch.isfinite(out[k]).all(), k
    assert out["R0"].max() <= 1.0 + 1e-6 and out["R"].min() >= 0 and out["R"].max() <= 1
    assert float(build_start(torch.zeros(1, 3, 16, 16), CFG)["sigma_r"]) >= CFG.sigma_r_min * (1 - 1e-5)   # flat image: sigma_r > 0 (float32 rounding)


def test_straight_through_projection():
    x = torch.tensor([-0.5, 0.2, 1.7], requires_grad=True)
    y = project_st(x, 0.0, 1.0)
    assert torch.equal(y.detach(), torch.tensor([0.0, 0.2, 1.0]))   # forward value is the clamp
    (y * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    assert torch.equal(x.grad, torch.tensor([1.0, 2.0, 3.0]))        # gradient passes through the unclipped values, also outside the range


def test_network_start_is_exact_size_and_any_image_size():
    net = Phase6Net(CFG)
    assert sum(p.numel() for p in net.parameters()) == 128872          # decision 7b
    x = dark_image(1, h=37, w=53)
    out = net(x)
    assert out["R"].shape == x.shape and out["L"].shape == (1, 1, 37, 53)
    assert torch.equal(out["R"], out["R_start"]) and torch.equal(out["L"], out["L_start"])   # zero-initialised last conv


def test_gradients_reach_all_parameters():
    net = Phase6Net(CFG)
    torch.nn.init.normal_(net.net.out.weight, std=0.05)               # break the zero start only for this test
    CFG2 = Phase6Config(w4=0.4)
    net.cfg = CFG2
    x = dark_image(2, h=32, w=32)
    total_loss(net(x), x, CFG2)["L_total"].backward()
    bad = [n for n, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0]
    assert not bad, bad


def test_output_is_R_not_R_times_L():
    net = Phase6Net(CFG).eval()
    x = dark_image(1)
    out = net(x)
    enh = net.enhance(x)
    assert torch.equal(enh, out["R"].clamp(0, 1))
    assert not torch.allclose(enh, out["R"] * out["L"], atol=1e-3)


def _hand_L3(L, R, theta, k):
    """Independent, loop-based version of Loss 3 for one image (L: HxW, R: 3xHxW)."""
    H, W = L.shape
    Rs = np.zeros((3, H, W))
    for c in range(3):
        for y in range(H):
            for x in range(W):
                ys, ye, xs, xe = max(0, y - k // 2), min(H, y + k // 2 + 1), max(0, x - k // 2), min(W, x + k // 2 + 1)
                Rs[c, y, x] = R[c, ys:ye, xs:xe].mean()          # mean over the valid window only
    gx = np.abs(Rs[:, :, 1:] - Rs[:, :, :-1]).mean(0)             # channel mean
    gy = np.abs(Rs[:, 1:, :] - Rs[:, :-1, :]).mean(0)
    lx, ly = np.abs(L[:, 1:] - L[:, :-1]), np.abs(L[1:, :] - L[:-1, :])
    return (lx * np.exp(-theta * gx)).mean() + (ly * np.exp(-theta * gy)).mean()


def test_losses_values():
    x = dark_image(2)
    st = build_start(x, CFG)
    ok = ((st["L0"] / st["F"].clamp_min(CFG.eps_div) <= 1.0) & (st["F"] > CFG.eps_div)).float()
    assert float(((st["R_start"] * st["L_start"] - x).abs().amax(1, keepdim=True) * ok).max()) < 1e-5
    L = torch.full((1, 1, 16, 16), 0.3)
    assert float(loss_L_smooth(L, torch.rand(1, 3, 16, 16), CFG)) == 0.0     # constant L: no smoothness cost
    assert float(loss_R_smooth(torch.full((1, 3, 20, 20), 0.4), CFG)) == 0.0
    g = torch.Generator().manual_seed(3)
    Rr, Lr, Ir = torch.rand(1, 3, 9, 11, generator=g), torch.rand(1, 1, 9, 11, generator=g), torch.rand(1, 3, 9, 11, generator=g)
    Fr = torch.rand(1, 1, 9, 11, generator=g)
    assert abs(float(loss_rec(Rr, Lr, Ir)) - np.abs(Rr[0].numpy() * Lr[0].numpy() - Ir[0].numpy()).mean()) < 1e-6      # L1 by hand
    assert abs(float(loss_anchor(Rr, Fr)) - np.abs(Rr[0].numpy().max(0) - Fr[0, 0].numpy()).mean()) < 1e-6              # L2 by hand
    for theta, k in ((0.1, 5), (2.0, 5), (0.1, 3)):                                                                       # L3 by hand: theta, mean filter, exp weight, channel mean
        v = float(loss_L_smooth(Lr, Rr, Phase6Config(theta=theta, w3_mean_k=k)))
        assert abs(v - _hand_L3(Lr[0, 0].numpy(), Rr[0].numpy(), theta, k)) < 1e-5, (theta, k)
    assert abs(float(loss_L_smooth(Lr, Rr, Phase6Config(theta=0.1))) - float(loss_L_smooth(Lr, Rr, Phase6Config(theta=2.0)))) > 1e-4


def test_total_loss_applies_each_weight():
    x = dark_image(1, 24, 24)
    cfg = Phase6Config(w1=1.0, w2=2.0, w3=3.0, w4=5.0)
    out = Phase6Net(cfg)(x)
    t = total_loss(out, x, cfg)
    assert abs(float(t["L_total"]) - (1.0 * float(t["L1"]) + 2.0 * float(t["L2"]) + 3.0 * float(t["L3"]) + 5.0 * float(t["L4"]))) < 1e-6
    assert min(float(t["L1"]), float(t["L2"]), float(t["L3"]), float(t["L4"])) >= 0 and float(t["L3"]) > 0 and float(t["L4"]) > 0
    cfg2 = Phase6Config(w1=5.0, w2=3.0, w3=2.0, w4=1.0)                                        # swapped weights give a different total
    assert abs(float(total_loss(out, x, cfg2)["L_total"]) - float(t["L_total"])) > 1e-5


def test_charbonnier_switch():
    g = torch.Generator().manual_seed(5)
    L = torch.rand(1, 1, 12, 12, generator=g) * 0.5 + 0.3
    I = torch.rand(1, 3, 12, 12, generator=g)
    R0 = I / L
    sign = torch.where(torch.rand(1, 3, 12, 12, generator=g) > 0.5, 1.0, -1.0)
    def gnorm(c):
        R = (R0 + 1e-6 * sign).requires_grad_(True)             # residual of rounding size, random sign
        loss_rec(R, L, I, c).backward()
        return float(R.grad.norm())
    cc = Phase6Config(rec_loss="charbonnier")
    assert gnorm(Phase6Config()) > 100 * gnorm(cc) > 0            # L1: constant-size gradient at tiny residuals; Charbonnier: ~0
    e = torch.tensor([0.0, 0.5, -0.7])
    for x in e:                                                     # value: zero at 0, within eps of |e| elsewhere
        v = float(loss_rec(torch.tensor([[[[float(x)]]]]).repeat(1, 3, 1, 1) + 0.0, torch.ones(1, 1, 1, 1), torch.zeros(1, 3, 1, 1), cc))
        assert abs(v - abs(float(x))) <= cc.charb_eps + 1e-7
    assert float(loss_rec(torch.zeros(1, 3, 2, 2), torch.ones(1, 1, 2, 2), torch.zeros(1, 3, 2, 2), cc)) == 0.0
    st = build_start(dark_image(1), CFG)
    assert abs(float(loss_anchor(st["R_start"], st["F"], cc)) - float(loss_anchor(st["R_start"], st["F"], CFG))) < 5e-3
    try:
        loss_rec(torch.rand(1, 3, 2, 2), torch.rand(1, 1, 2, 2), torch.rand(1, 3, 2, 2), Phase6Config(rec_loss="bad"))
    except ValueError:
        pass
    else:
        raise AssertionError("unknown rec_loss must raise")


def test_out_bound_switch_and_defaults_unchanged():
    x = dark_image(2, 32, 32)
    net = Phase6Net(Phase6Config(out_bound=0.05))
    out = net(x)
    assert torch.equal(out["R"], out["R_start"]) and torch.equal(out["L"], out["L_start"])        # zero start still exact
    torch.nn.init.normal_(net.net.out.weight, std=5.0)                                              # huge raw outputs
    out = net(x)
    assert float(out["dR"].abs().max()) <= 0.05 * (1 + 1e-5) and float(out["dL"].abs().max()) <= 0.05 * (1 + 1e-5) and float(out["dR"].abs().max()) > 0.04   # float32 rounding of 0.05
    net0 = Phase6Net(Phase6Config())
    torch.nn.init.normal_(net0.net.out.weight, std=5.0)
    assert float(net0(x)["dR"].abs().max()) > 1.0                                                   # default: unbounded
    small = Phase6Net(Phase6Config(out_bound=0.5))                                                  # slope 1 near zero: tiny outputs unchanged
    plain = Phase6Net(Phase6Config())
    small.load_state_dict(plain.state_dict())
    torch.nn.init.normal_(small.net.out.weight, std=1e-3)
    plain.net.out.weight.data.copy_(small.net.out.weight.data)
    assert torch.allclose(small(x)["dR"], plain(x)["dR"], atol=2e-4)
    try:
        Phase6Net(Phase6Config(out_bound=-1.0))(x)
    except ValueError:
        pass
    else:
        raise AssertionError("negative out_bound must raise")
    a, b = Phase6Config(), Phase6Config(rec_loss="l1", out_bound=None)                              # defaults = the agreed design
    xx = dark_image(1, 24, 24)
    na = Phase6Net(a); nb = Phase6Net(b); nb.load_state_dict(na.state_dict())
    a.w4 = b.w4 = 0.1
    assert float(total_loss(na(xx), xx, a)["L_total"]) == float(total_loss(nb(xx), xx, b)["L_total"])


def test_loss3_weight_detach():
    L = torch.rand(1, 1, 16, 16, requires_grad=True)
    R = torch.rand(1, 3, 16, 16, requires_grad=True)
    loss_L_smooth(L, R, Phase6Config(detach_w3=True)).backward()
    assert (R.grad is None or R.grad.abs().sum() == 0) and L.grad.abs().sum() > 0
    R2 = R.detach().clone().requires_grad_(True)
    loss_L_smooth(L, R2, Phase6Config(detach_w3=False)).backward()
    assert R2.grad.abs().sum() > 0


def test_loss4_finite_on_dark_noisy_images():
    R = (dark_image(2, 48, 48, sig=0.02) * 3).clamp(0, 1).requires_grad_(True)
    v = loss_R_smooth(R, CFG)
    v.backward()
    assert torch.isfinite(v) and v >= 0 and torch.isfinite(R.grad).all()


def test_balance_sets_w4_once_and_matches_rule():
    x = dark_image(8, 40, 40, sig=0.006)
    c1 = Phase6Config()
    w4 = set_w4(x, c1, verbose=False)
    g = term_gradient_norms(x[:8], Phase6Config(), perturb=False, seed=0)
    assert w4 > 0 and math.isfinite(w4) and c1.w4 == w4
    assert abs(w4 * g["L4"] - c1.w3 * g["L3"]) / (c1.w3 * g["L3"]) < 1e-5     # w4*|grad L4| = ratio * w3*|grad L3| (batch of 8 = one batch)
    c2 = Phase6Config(balance_ratio=2.0)
    assert abs(set_w4(x, c2, verbose=False) / w4 - 2.0) < 1e-5
    assert set_w4(x, Phase6Config(), verbose=False) == w4                       # deterministic
    try:
        total_loss(Phase6Net(Phase6Config())(x[:1]), x[:1], Phase6Config())     # w4 not set -> refuse
    except ValueError:
        pass
    else:
        raise AssertionError("total_loss must refuse to run without w4")


def test_balance_gradient_is_the_one_the_network_corrections_receive():
    from phase6.losses import raw_terms
    x = dark_image(2, 32, 32)
    st = build_start(x, CFG)
    dR, dL = torch.zeros_like(st["R_start"], requires_grad=True), torch.zeros_like(st["L_start"], requires_grad=True)
    out = {**st, "R": project_st(st["R_start"] + dR, 0, 1), "L": project_st(st["L_start"] + dL, 0, 1)}
    L4 = raw_terms(out, x, CFG)["L4"]
    gR, gL = torch.autograd.grad(L4, (dR, dL), allow_unused=True)
    own = float(gR.norm()) if gL is None else float(torch.sqrt(gR.norm() ** 2 + gL.norm() ** 2))
    assert abs(own - term_gradient_norms(x, CFG)["L4"]) / own < 1e-5
    # (no finite-difference check: L4 uses a min-max window and the projection is straight-through, so it is not smooth)


def test_training_from_zero_init_moves_the_network():
    cfg = Phase6Config(w4=0.4)
    net = Phase6Net(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    x = dark_image(2, 32, 32)
    w0 = net.net.out.weight.detach().clone()
    t = total_loss(net(x), x, cfg)["L_total"]
    t.backward()
    assert net.net.out.weight.grad.abs().sum() > 0                    # only the zero-initialised last layer has gradient at step 1
    assert net.net.inc.weight.grad is None or net.net.inc.weight.grad.abs().sum() == 0
    opt.step()
    assert (net.net.out.weight - w0).abs().sum() > 0
    opt.zero_grad()
    total_loss(net(x), x, cfg)["L_total"].backward()
    assert net.net.inc.weight.grad.abs().sum() > 0                    # after one step the earlier layers get gradient too


def test_native_dataset_and_crop_mode_run():
    import subprocess
    import sys
    from PIL import Image
    from phase6.data import NativeDataset
    with tempfile.TemporaryDirectory() as d:
        low, high = os.path.join(d, "low"), os.path.join(d, "high")
        os.makedirs(low)
        os.makedirs(high)
        rng = np.random.RandomState(1)
        for i in range(6):
            a = (rng.rand(48, 72, 3) ** 3 * 60).astype("uint8")
            Image.fromarray(a).save(os.path.join(low, f"{i}.png"))
            Image.fromarray(np.clip(a.astype(int) * 3, 0, 255).astype("uint8")).save(os.path.join(high, f"{i}.png"))
        full = NativeDataset(low, ["0.png"], high)[0]
        assert full["low"].shape == (3, 48, 72) and full["high"].shape == (3, 48, 72)             # native size, no resize
        raw = np.asarray(Image.open(os.path.join(low, "0.png")).convert("RGB"), dtype=np.float32) / 255.0
        assert np.array_equal(full["low"].permute(1, 2, 0).numpy(), raw)                          # pixels unchanged
        c = NativeDataset(low, ["0.png"], high, patch=32, random_crop=False)[0]
        assert c["low"].shape == (3, 32, 32) and c["high"].shape == (3, 32, 32)
        crops = {tuple(NativeDataset(low, ["0.png"], patch=32, random_crop=True)[0]["low"].flatten()[:5].tolist()) for _ in range(12)}
        assert len(crops) > 1                                                                       # crops really are random
        out = os.path.join(d, "run")
        r = subprocess.run([sys.executable, "-m", "phase6.train", "--train_dir", low, "--train_high_dir", high, "--out_dir", out,
                            "--epochs", "1", "--batch_size", "3", "--patch_size", "32", "--val_count", "2", "--num_workers", "0",
                            "--device", "cpu", "--show_every", "1", "--balance_images", "4", "--bil_radius", "2",
                            "--crop_mode", "random_crop", "--rec_loss", "charbonnier", "--out_bound", "0.5", "--grad_clip", "1.0"], capture_output=True, text=True, cwd=os.getcwd())
        assert r.returncode == 0, r.stderr[-2000:]
        assert "native resolution" in r.stdout and "PSNR(RGB)" in r.stdout
        assert "rec_loss=charbonnier" in r.stdout and "out_bound=0.5" in r.stdout and "grad_clip=1.0" in r.stdout


def test_training_smoke_run():
    import subprocess
    import sys
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        low, high = os.path.join(d, "low"), os.path.join(d, "high")
        os.makedirs(low)
        os.makedirs(high)
        rng = np.random.RandomState(0)
        for i in range(12):
            a = (rng.rand(40, 40, 3) ** 3 * 60).astype("uint8")
            Image.fromarray(a).save(os.path.join(low, f"{i}.png"))
            Image.fromarray(np.clip(a.astype(int) * 3, 0, 255).astype("uint8")).save(os.path.join(high, f"{i}.png"))
        out = os.path.join(d, "run")
        r = subprocess.run([sys.executable, "-m", "phase6.train", "--train_dir", low, "--train_high_dir", high, "--out_dir", out,
                            "--epochs", "2", "--batch_size", "4", "--patch_size", "40", "--val_count", "3", "--num_workers", "0",
                            "--device", "cpu", "--show_every", "1", "--balance_images", "6", "--bil_radius", "2"],
                           capture_output=True, text=True, cwd=os.getcwd())
        assert r.returncode == 0, r.stderr[-2000:]
        assert os.path.exists(os.path.join(out, "best.pth")) and os.path.exists(os.path.join(out, "last.pth"))
        assert "w4 =" in r.stdout and "val_loss=" in r.stdout and "PSNR(RGB)" in r.stdout
        import json, re
        w4 = json.load(open(os.path.join(out, "config.json")))["phase6"]["w4"]
        assert w4 is not None and w4 > 0 and math.isfinite(w4)                                       # w4 was calculated and saved
        vals = [float(v) for v in re.findall(r"val_loss=([0-9.eE+-]+)", r.stdout)]
        assert len(vals) == 2 and all(math.isfinite(v) for v in vals)
        r2 = subprocess.run([sys.executable, "-m", "phase6.evaluate", "--checkpoint", os.path.join(out, "best.pth"), "--low_dir", low,
                             "--high_dir", high, "--size", "40", "--device", "cpu"], capture_output=True, text=True, cwd=os.getcwd())
        assert r2.returncode == 0, r2.stderr[-2000:]
        nums = [float(v) for v in re.findall(r"[0-9]+\.[0-9]+", r2.stdout)]
        assert len(nums) == 4 and all(math.isfinite(v) for v in nums), r2.stdout


def test_arctan_target_matches_hand_computation_and_keeps_exact_start():
    assert Phase6Config().target == "he"                                  # default unchanged
    x = dark_image(2)
    cfg = Phase6Config(target="arctan")
    st = build_start(x, cfg)
    L0, Ls = st["L0"], st["L_s"]
    for b in range(2):                                                    # hand computation per image, in float64
        m = float(L0[b].double().mean())
        psi = 10.0 + (1.0 - m) / m
        want = (2.0 / math.pi) * torch.atan(psi * Ls[b].double())
        assert abs(float(st["psi"][b]) - psi) < 1e-3 * psi
        assert (st["F"][b].double() - want).abs().max() < 1e-5
    ok = (L0 / st["F"].clamp_min(cfg.eps_div) <= 1.0) & (st["F"] > cfg.eps_div) & (L0 > cfg.eps_div)
    rec = (st["R_start"] * st["L_start"] - x).abs().amax(1, keepdim=True)
    assert ok.float().mean() > 0.9 and rec[ok].max() < 1e-5               # start state still exact where defined
    assert st["F"].min() >= 0 and st["F"].max() <= 1
    # the bright image gets a smaller psi than the dark one (psi falls as the mean rises)
    y = torch.stack([x[0] * 0.3, x[0]])
    psi_y = build_start(y, cfg)["psi"]
    assert float(psi_y[0]) > float(psi_y[1])                              # image 0 is the darker one, so its psi is larger


def test_unknown_target_is_rejected():
    try:
        build_start(dark_image(1), Phase6Config(target="nope"))
    except ValueError:
        return
    raise AssertionError("unknown target was accepted")


def test_rec_tol_hinge_value_gradient_and_default():
    g = torch.Generator().manual_seed(5)
    R, L, I = torch.rand(2, 3, 8, 9, generator=g), torch.rand(2, 1, 8, 9, generator=g), torch.rand(2, 3, 8, 9, generator=g)
    sig = torch.tensor([0.05, 0.2])
    cfg = Phase6Config(rec_tol=4.0)
    e = np.abs(R.numpy() * L.numpy() - I.numpy())
    want = np.maximum(e - 4.0 * sig.numpy().reshape(2, 1, 1, 1), 0.0).mean()                  # hinge by hand
    assert abs(float(loss_rec(R, L, I, cfg, sig)) - want) < 1e-6
    assert abs(float(loss_rec(R, L, I)) - e.mean()) < 1e-6 and abs(float(loss_rec(R, L, I, Phase6Config())) - e.mean()) < 1e-6   # default: plain L1
    Rg = (I / L.clamp_min(0.5) + 0.0).clone().requires_grad_(True)                           # error inside the band -> zero cost, zero gradient
    v = loss_rec(Rg, L.clamp_min(0.5), I, cfg, sig)
    v.backward()
    assert float(v) == 0.0 and float(Rg.grad.abs().max()) == 0.0
    big = torch.full((1, 3, 6, 6), 0.9, requires_grad=True)                                  # error outside the band -> slope L / N
    Lb, Ib = torch.full((1, 1, 6, 6), 0.5), torch.zeros(1, 3, 6, 6)
    loss_rec(big, Lb, Ib, Phase6Config(rec_tol=1.0), torch.tensor([0.1])).backward()
    assert abs(float(big.grad[0, 0, 0, 0]) - 0.5 / big.numel()) < 1e-9
    try:
        loss_rec(R, L, I, cfg)
    except ValueError:
        return
    raise AssertionError("rec_tol without sigma was accepted")


def test_rec_tol_start_state_zero_and_w4_inputs_unchanged():
    x = dark_image(2)
    a = term_gradient_norms(x, Phase6Config(target="arctan"))
    b = term_gradient_norms(x, Phase6Config(target="arctan", rec_tol=4.0))
    assert abs(a["L3"] - b["L3"]) < 1e-12 and abs(a["L4"] - b["L4"]) < 1e-12 and abs(a["L2"] - b["L2"]) < 1e-12   # w4 rule uses L3 and L4 only
    assert b["L1"] == 0.0                                                                                       # exact start: no gradient from L1 inside the band
    net = Phase6Net(Phase6Config(target="arctan", rec_tol=4.0))
    out = net(x)
    assert float(raw_terms(out, x, net.cfg)["L1"]) < 1e-9


def test_r_smooth_tv_switch():
    R = torch.rand(2, 3, 7, 9, generator=torch.Generator().manual_seed(4))
    n = R.numpy()
    want = np.abs(n[..., :, 1:] - n[..., :, :-1]).mean() + np.abs(n[..., 1:, :] - n[..., :-1, :]).mean()     # TV by hand
    assert abs(float(loss_R_smooth(R, Phase6Config(r_smooth="tv"))) - want) < 1e-6
    assert float(loss_R_smooth(torch.full((1, 3, 8, 8), 0.4), Phase6Config(r_smooth="tv"))) == 0.0
    assert abs(float(loss_R_smooth(R, Phase6Config())) - float(loss_R_smooth(R, Phase6Config(r_smooth="xexp")))) == 0.0   # default = xexp, unchanged
    assert abs(float(loss_R_smooth(R, Phase6Config())) - want) > 1e-4
    try:
        loss_R_smooth(R, Phase6Config(r_smooth="nope"))
    except ValueError:
        pass
    else:
        raise AssertionError("unknown r_smooth accepted")
    cfg = Phase6Config(target="arctan", r_smooth="tv", rec_tol=4.0)
    w4 = set_w4(dark_image(2), cfg, verbose=False)                     # the 8b rule runs with the TV form
    assert w4 > 0 and math.isfinite(w4)


def test_r_smooth_tanh_tv_hand_value_limits_and_balance():
    from phase6.losses import _tanh_tv
    # by hand, one row of one channel: values 0, 0.1, 0.1, 0.5 -> |dx| = 0.1, 0, 0.4 ; c = 0.2 everywhere
    R = torch.tensor([[[[0.0, 0.1, 0.1, 0.5]]]]).repeat(1, 3, 2, 1)                   # (1, 3, 2, 4); rows identical, so dy = 0
    c = torch.full((1, 1, 2, 4), 0.2)
    want_x = np.mean([0.2 * math.tanh(0.1 / 0.2), 0.0, 0.2 * math.tanh(0.4 / 0.2)])  # mean over the 3 dx positions (same in every row and channel)
    assert abs(float(_tanh_tv(R, c)) - want_x) < 1e-6                                  # the dy part is exactly 0
    # limits: small gradients behave like TV (gradient ~1), large gradients are nearly free (gradient ~0)
    for g, lo, hi in ((1e-4, 0.999, 1.0001), (2.0, 0.0, 0.01)):
        x = torch.tensor([[[[0.0, g]]]], requires_grad=True)
        _tanh_tv(x, torch.full((1, 1, 1, 2), 0.2)).backward()
        gr = abs(float(x.grad[0, 0, 0, 1])) * 1.0                                      # one dx position, mean over 1 -> d loss / d x = sech^2(g / c)
        assert lo <= gr <= hi, (g, gr)
    # in loss_R_smooth: c is built from sigma, F, L0 and detached
    cfg = Phase6Config(target="arctan", r_smooth="tanh_tv")
    x = dark_image(2)
    st = build_start(x, cfg)
    Rr = st["R_start"].clone().requires_grad_(True)
    out = {**st, "R": Rr, "L": st["L_start"]}
    v = loss_R_smooth(Rr, cfg, out)
    c = (cfg.r_smooth_c * st["sigma"].view(-1, 1, 1, 1) * st["F"] / st["L0"].clamp_min(cfg.eps_div)).clamp_min(1e-6)
    assert abs(float(v) - float(_tanh_tv(st["R_start"], c))) < 1e-7
    assert float(loss_R_smooth(torch.full((1, 3, 8, 8), 0.4), cfg, {"sigma": torch.ones(1), "F": torch.full((1, 1, 8, 8), 0.5), "L0": torch.full((1, 1, 8, 8), 0.2)})) == 0.0
    try:
        loss_R_smooth(Rr, cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("tanh_tv without start-state terms accepted")
    assert Phase6Config().r_smooth == "xexp" and Phase6Config().r_smooth_c == 4.0           # defaults unchanged
    cfg2 = Phase6Config(target="arctan", r_smooth="tanh_tv", rec_tol=4.0)
    w4 = set_w4(dark_image(2), cfg2, verbose=False)                                       # the 8b rule runs with this form
    assert w4 > 0 and math.isfinite(w4)


def test_gray_world_output_step():
    R = torch.rand(2, 3, 6, 7, generator=torch.Generator().manual_seed(8)) * 0.5 + 0.2          # no clipping expected
    out = color_balance(R, "gray_world")
    m_in, m_out = R.mean((2, 3)), out.mean((2, 3))
    want = R * (m_in.mean(1, keepdim=True) / m_in).view(2, 3, 1, 1)                               # by hand: channel c scaled by mean_all / mean_c
    assert (out - want.clamp(0, 1)).abs().max() < 1e-6
    assert (m_out - m_out.mean(1, keepdim=True)).abs().max() < 1e-6                             # the three channel means are now equal
    assert (m_out.mean(1) - m_in.mean(1)).abs().max() < 1e-6                                    # overall mean kept
    assert torch.equal(color_balance(R, "none"), R)
    assert color_balance(R * 3.0, "gray_world").max() <= 1.0 and color_balance(R * 3.0, "gray_world").min() >= 0.0
    try:
        color_balance(R, "nope")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown mode accepted")
    x = dark_image(2)
    base = Phase6Net(Phase6Config(target="arctan"))
    gw = Phase6Net(Phase6Config(target="arctan", out_color_balance="gray_world")); gw.load_state_dict(base.state_dict())
    assert torch.allclose(gw.enhance(x), color_balance(base.enhance(x), "gray_world"))           # enhance() applies it, forward is unchanged
    assert torch.equal(gw(x)["R"], base(x)["R"])
    assert Phase6Config().out_color_balance == "none"                                           # default off


def test_gray_world_luma_keeps_pixel_luma_and_colour_direction():
    R = torch.rand(2, 3, 6, 7, generator=torch.Generator().manual_seed(9)) * 0.4 + 0.2          # no clipping expected
    R[:, 1] += 0.15                                                                              # a colour cast, so gray_world really changes something
    out, gw = color_balance(R, "gray_world_luma"), color_balance(R, "gray_world")
    w = torch.tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1) / 255.0
    assert ((out * w).sum(1) - (R * w).sum(1)).abs().max() < 1e-5                               # every pixel keeps its luma
    assert (out - R).abs().max() > 1e-3                                                         # but the colour did change
    cross = out[:, 0] * gw[:, 1] - out[:, 1] * gw[:, 0]                                          # same colour direction as gray_world at each pixel
    assert cross.abs().max() < 1e-5
    assert torch.equal(color_balance(R, "none"), R)
    assert Phase6Config().out_color_balance == "none"


def test_cored_detail_hand_computation_switches_and_default_off():
    x = dark_image(2)
    net = Phase6Net(Phase6Config(target="arctan"))
    st = net(x)
    cfg = net.cfg
    # gaussian_blur: a constant image stays constant, and the weights sum to one
    c = torch.full((1, 3, 9, 11), 0.37)
    assert (gaussian_blur(c, 2.0) - c).abs().max() < 1e-6
    # by hand: R + soft_threshold(R_start - blur(R_start), T), T = k * sigma * F / max(L0, eps)
    Rh = st["R"].clamp(0, 1)
    d = st["R_start"] - gaussian_blur(st["R_start"], cfg.detail_sigma)
    T = cfg.detail_k * st["sigma"].view(-1, 1, 1, 1) * st["F"] / st["L0"].clamp_min(cfg.eps_div)
    want = (Rh + torch.sign(d) * (d.abs() - T).clamp_min(0)).clamp(0, 1)
    assert torch.allclose(add_cored_detail(Rh, st, cfg), want, atol=1e-7)
    # a huge threshold removes all detail: the output is R; k = 0 keeps all of it
    big = Phase6Config(target="arctan", detail_k=1e6)
    assert torch.allclose(add_cored_detail(Rh, st, big), Rh, atol=1e-7)
    zero = Phase6Config(target="arctan", detail_k=0.0)
    assert torch.allclose(add_cored_detail(Rh, st, zero), (Rh + d).clamp(0, 1), atol=1e-6)
    # enhance(): default off keeps the old output; "cored" adds the step; forward is unchanged; unknown mode is rejected
    on = Phase6Net(Phase6Config(target="arctan", out_detail="cored")); on.load_state_dict(net.state_dict())
    assert Phase6Config().out_detail == "none"
    assert torch.allclose(net.enhance(x), Rh, atol=1e-7)
    assert torch.allclose(on.enhance(x), add_cored_detail(Rh, on(x), on.cfg), atol=1e-7)
    assert torch.equal(on(x)["R"], net(x)["R"])
    both = Phase6Net(Phase6Config(target="arctan", out_detail="cored", out_color_balance="gray_world_luma")); both.load_state_dict(net.state_dict())
    assert torch.allclose(both.enhance(x), color_balance(on.enhance(x), "gray_world_luma"), atol=1e-7)   # detail first, then colour
    bad = Phase6Net(Phase6Config(target="arctan", out_detail="nope"))
    try:
        bad.enhance(x)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown out_detail accepted")


def test_r_smooth_split_hand_value_and_balance():
    from phase6.losses import _split_smooth, _tanh_tv
    R = torch.rand(2, 3, 7, 9, generator=torch.Generator().manual_seed(11)) * 0.8 + 0.1
    c = torch.full((2, 1, 7, 9), 0.05)
    n = R.numpy().astype(np.float64)
    Y = 0.299 * n[:, 0] + 0.587 * n[:, 1] + 0.114 * n[:, 2]
    C = np.stack([n[:, 2] - Y, n[:, 0] - Y], axis=1)                                           # chroma channels B - Y, R - Y
    tv_c = np.abs(C[..., :, 1:] - C[..., :, :-1]).mean() + np.abs(C[..., 1:, :] - C[..., :-1, :]).mean()
    luma_part = float(_tanh_tv(torch.from_numpy(Y).float().unsqueeze(1), c))
    assert abs(float(_split_smooth(R, c)) - (tv_c + luma_part)) < 1e-5                           # by hand: chroma TV + tanh-TV of the luma
    # a pure luma change (R, G, B all shifted by the same amount) leaves the chroma term at 0
    base = torch.full((1, 3, 6, 6), 0.4); ramp = base + torch.linspace(0, 0.3, 6).view(1, 1, 1, 6)
    cc = torch.full((1, 1, 6, 6), 0.05)
    assert abs(float(_split_smooth(ramp, cc)) - float(_tanh_tv(luma_bt601(ramp), cc))) < 1e-6
    # a pure colour change (luma constant) leaves the luma term at ~0: green up, red and blue down so that 0.299 dR + 0.587 dG + 0.114 dB = 0
    d = torch.tensor([0.1, -0.1, 0.0]); d[2] = -(0.299 * d[0] + 0.587 * d[1]) / 0.114
    col = base + d.view(1, 3, 1, 1) * torch.linspace(0, 1, 6).view(1, 1, 1, 6)
    assert float(_tanh_tv(luma_bt601(col), cc)) < 1e-6 and float(_split_smooth(col, cc)) > 1e-3
    cfg = Phase6Config(target="arctan", r_smooth="split", rec_tol=4.0)
    x = dark_image(2); st = build_start(x, cfg)
    assert float(loss_R_smooth(st["R_start"], cfg, st)) > 0
    try:
        loss_R_smooth(st["R_start"], cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("split without start-state terms accepted")
    w4 = set_w4(x, cfg, verbose=False)                                                          # the 8b rule runs with this form
    assert w4 > 0 and math.isfinite(w4)
    assert Phase6Config().r_smooth == "xexp"


def test_cored_luma_detail_hand_computation_and_switch():
    x = dark_image(2)
    net = Phase6Net(Phase6Config(target="arctan"))
    st = net(x); cfg = net.cfg
    Rh = st["R"].clamp(0, 1)
    y = luma_bt601(st["R_start"]); d = y - gaussian_blur(y, cfg.detail_sigma)
    T = cfg.detail_k * st["sigma"].view(-1, 1, 1, 1) * st["F"] / st["L0"].clamp_min(cfg.eps_div)
    want = (Rh + torch.sign(d) * (d.abs() - T).clamp_min(0)).clamp(0, 1)                         # by hand: luma detail, same amount in all channels
    got = add_cored_luma_detail(Rh, st, cfg)
    assert torch.allclose(got, want, atol=1e-7)
    inner = (Rh > 0.02) & (Rh < 0.98)                                                            # away from the clamp the three channels get the same offset
    off = (got - Rh)
    assert ((off[:, 0:1] - off[:, 1:2]).abs() * (inner[:, 0:1] & inner[:, 1:2]).float()).max() < 1e-6
    assert torch.allclose(add_cored_luma_detail(Rh, st, Phase6Config(target="arctan", detail_k=1e6)), Rh, atol=1e-7)
    on = Phase6Net(Phase6Config(target="arctan", out_detail="cored_luma")); on.load_state_dict(net.state_dict())
    assert torch.allclose(on.enhance(x), add_cored_luma_detail(Rh, on(x), on.cfg), atol=1e-7)
    assert torch.equal(on(x)["R"], net(x)["R"])                                                  # forward unchanged
    assert Phase6Config().out_detail == "none"


def test_r_smooth_split_lor_hand_value_force_and_balance():
    from phase6.losses import _lorentz_tv, _split_smooth
    # by hand, one row: values 0, 0.1, 0.1, 0.5 -> |dx| = 0.1, 0, 0.4 ; c = 0.2
    R = torch.tensor([[[[0.0, 0.1, 0.1, 0.5]]]]).repeat(1, 3, 2, 1)
    c = torch.full((1, 1, 2, 4), 0.2)
    want = np.mean([0.2 * math.log(1 + (0.1 / 0.2) ** 2), 0.0, 0.2 * math.log(1 + (0.4 / 0.2) ** 2)])
    assert abs(float(_lorentz_tv(R, c)) - want) < 1e-6
    # force (derivative on one difference): ~0 for d << c, 1 at d = c, small again for d >> c
    for g, lo, hi in ((1e-4, 0.0, 0.001), (0.2, 0.9999, 1.0001), (5.0, 0.0, 0.1)):
        x = torch.tensor([[[[0.0, g]]]], requires_grad=True)
        _lorentz_tv(x, torch.full((1, 1, 1, 2), 0.2)).backward()
        assert lo <= abs(float(x.grad[0, 0, 0, 1])) <= hi, g
    # split: a pure luma change gives the luma term only; a pure colour change leaves the luma term at ~0
    base = torch.full((1, 3, 6, 6), 0.4); ramp = base + torch.linspace(0, 0.3, 6).view(1, 1, 1, 6)
    cc = torch.full((1, 1, 6, 6), 0.05)
    assert abs(float(_split_smooth(ramp, cc, luma="lorentz")) - float(_lorentz_tv(luma_bt601(ramp), cc))) < 1e-6
    d = torch.tensor([0.1, -0.1, 0.0]); d[2] = -(0.299 * d[0] + 0.587 * d[1]) / 0.114
    col = base + d.view(1, 3, 1, 1) * torch.linspace(0, 1, 6).view(1, 1, 1, 6)
    assert float(_lorentz_tv(luma_bt601(col), cc)) < 1e-6 and float(_split_smooth(col, cc, luma="lorentz")) > 1e-3
    assert abs(float(_split_smooth(ramp, cc)) - float(_split_smooth(ramp, cc, luma="lorentz"))) > 1e-6   # the switch changes the value
    cfg = Phase6Config(target="arctan", r_smooth="split_lor", rec_tol=4.0)
    x = dark_image(2); st = build_start(x, cfg)
    assert float(loss_R_smooth(st["R_start"], cfg, st)) > 0
    try:
        loss_R_smooth(st["R_start"], cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("split_lor without start-state terms accepted")
    w4 = set_w4(x, cfg, verbose=False)
    assert w4 > 0 and math.isfinite(w4)
    assert Phase6Config().r_smooth == "xexp"


def test_kan_lite_bottleneck_shape_params_start_and_default():
    from phase6.model import KANLiteBlock, SmallUNet
    # block by hand: with zero weights the block is the identity; the RBF of a channel is a Gaussian bump on the grid over [-1, 1]
    b = KANLiteBlock(4, grid=5)
    for p_ in b.parameters():
        torch.nn.init.zeros_(p_)
    x = torch.randn(1, 4, 6, 6)
    assert torch.equal(b(x), x)
    with torch.no_grad():                                                       # only the 1x1 spline weight of (channel 0, bump 2 = centre 0) -> output 0
        b.spline.weight[0, 2, 0, 0] = 1.0
    x0 = torch.zeros(1, 4, 6, 6)                                                # tanh(0) = 0 = the centre of bump 2 -> phi = 1
    assert abs(float(b(x0)[0, 0, 0, 0]) - 1.0) < 1e-6
    xs = x0.clone(); xs[:, 0] = math.atanh(0.5)                                 # tanh = 0.5; width 0.5 -> exp(-1); the other bumps do not use this weight
    assert abs(float(b(xs)[0, 0, 0, 0]) - (xs[0, 0, 0, 0].item() + math.exp(-1.0))) < 1e-6
    # parameters: base 3x3 + spline 1x1 at 48 channels, grid 5
    assert sum(p_.numel() for p_ in KANLiteBlock(48, 5).parameters()) == (48 * 48 * 9 + 48) + (48 * 5 * 48 + 48)
    # network: default unchanged (128,872); the kan switch keeps the output shape and the exact start state (last conv zero-initialised)
    assert sum(p_.numel() for p_ in SmallUNet(Phase6Config()).parameters()) == 128872
    cfg = Phase6Config(target="arctan", bot_block="kan")
    net = Phase6Net(cfg)
    xin = dark_image(2)
    st = net(xin)
    assert torch.equal(st["R"], st["R_start"].clamp(0, 1)) and st["R"].shape == xin.shape
    assert Phase6Config().bot_block == "res"
    try:
        SmallUNet(Phase6Config(bot_block="nope"))
    except ValueError:
        pass
    else:
        raise AssertionError("unknown bot_block accepted")


def test_edge_keep_hand_value_rest_point_and_weight_rule():
    from phase6.balance import set_w4, set_w5
    from phase6.losses import _edge_keep, loss_edge_keep
    # by hand: one row, Ys = 0, 0.5, 0.5, 1.0 -> g(Ys) = 0.5, 0, 0.5 ; tau = 0.2 everywhere -> M = 1, 0, 1 (the middle difference is below tau)
    Ys = torch.tensor([[[[0.0, 0.5, 0.5, 1.0]]]]).repeat(1, 1, 2, 1)                  # rows identical: the vertical differences are 0 and never in M
    tau = torch.full((1, 1, 2, 4), 0.2)
    Y = torch.tensor([[[[0.0, 0.3, 0.3, 0.4]]]]).repeat(1, 1, 2, 1)                  # g(Y) = 0.3, 0, 0.1 -> lost: 0.2 and 0.4
    got = float(_edge_keep(Y, Ys, tau))
    assert abs(got - (0.2 + 0.4) * 2 / 4) < 1e-6, got                                 # sum over 2 rows = 1.2, divided by the 4 pixels in M
    assert float(_edge_keep(Ys, Ys, tau)) == 0.0                                      # R = R_start: nothing lost
    assert float(_edge_keep(Ys * 3.0, Ys, tau)) == 0.0                                # stronger edges cost nothing
    # gradient is 0 at exact equality (the start state is a rest point), and pulls the lost edge back when it is lost
    x = Ys.clone().requires_grad_(True)
    _edge_keep(x, Ys, tau).backward()
    assert float(x.grad.abs().max()) == 0.0
    x = Y.clone().requires_grad_(True)
    _edge_keep(x, Ys, tau).backward()
    assert float(x.grad[0, 0, 0, 1]) < 0 < float(x.grad[0, 0, 0, 0])                  # raises x[1] - x[0] (the lost edge between pixels 0 and 1)
    # in the loss: R = R_start gives 0; the switch adds L5; w5 must be set; the weight rule gives a finite positive number
    cfg = Phase6Config(target="arctan", r_smooth="split", rec_tol=4.0, edge_keep=True)
    x = dark_image(2); st = build_start(x, cfg)
    assert float(loss_edge_keep(st["R_start"], cfg, st)) == 0.0
    assert "L5" in raw_terms({**st, "R": st["R_start"], "L": st["L_start"]}, x, cfg)
    assert "L5" not in raw_terms({**st, "R": st["R_start"], "L": st["L_start"]}, x, Phase6Config(target="arctan", r_smooth="split", rec_tol=4.0))
    try:
        total_loss({**st, "R": st["R_start"], "L": st["L_start"]}, x, cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("edge_keep without w5 accepted")
    set_w4(x, cfg, verbose=False)
    w5 = set_w5(x, cfg, verbose=False)
    assert w5 > 0 and math.isfinite(w5)
    assert float(total_loss({**st, "R": st["R_start"], "L": st["L_start"]}, x, cfg)["L5"]) == 0.0
    assert Phase6Config().edge_keep is False and Phase6Config().w5 is None


def test_bright_keep_hand_value_rest_point_and_weight_rule():
    from phase6.balance import set_w4, set_w6
    from phase6.losses import loss_bright_keep
    cfg = Phase6Config(target="arctan", r_smooth="split", rec_tol=4.0, bright_keep=True)
    x = dark_image(2); st = build_start(x, cfg)
    Rs = st["R_start"]
    assert float(loss_bright_keep(Rs, cfg, st)) == 0.0                                  # R = R_start: nothing to hold
    # by hand: grey R_start at 0.2 and R at 0.5 / 0.3 in the two images -> luma means differ by 0.3 and 0.1 -> (0.09 + 0.01) / 2
    st2 = {"R_start": torch.full((2, 3, 4, 4), 0.2)}
    R = torch.cat([torch.full((1, 3, 4, 4), 0.5), torch.full((1, 3, 4, 4), 0.3)])
    assert abs(float(loss_bright_keep(R, cfg, st2)) - 0.05) < 1e-5
    x_ = Rs.clone().requires_grad_(True)                                                # gradient 0 at the start (rest point)
    loss_bright_keep(x_, cfg, st).backward()
    assert float(x_.grad.abs().max()) == 0.0
    x_ = (Rs + 0.1).requires_grad_(True)                                                # too bright -> the gradient pushes it down (positive grad)
    loss_bright_keep(x_, cfg, st).backward()
    assert float(x_.grad.min()) > 0
    # a darker/brighter local pattern with the same mean costs nothing
    pat = Rs.clone(); pat[:, :, :, ::2] += 0.05; pat[:, :, :, 1::2] -= 0.05
    assert float(loss_bright_keep(pat, cfg, st)) < 1e-9
    assert "L6" in raw_terms({**st, "R": Rs, "L": st["L_start"]}, x, cfg)
    assert "L6" not in raw_terms({**st, "R": Rs, "L": st["L_start"]}, x, Phase6Config(target="arctan", r_smooth="split", rec_tol=4.0))
    try:
        total_loss({**st, "R": Rs, "L": st["L_start"]}, x, cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("bright_keep without w6 accepted")
    set_w4(x, cfg, verbose=False)
    w6 = set_w6(x, cfg, verbose=False)
    assert w6 > 0 and math.isfinite(w6)
    assert float(total_loss({**st, "R": Rs, "L": st["L_start"]}, x, cfg)["L6"]) == 0.0
    assert Phase6Config().bright_keep is False and Phase6Config().w6 is None


def test_exposure_hold_hand_value_switch_and_default():
    from phase6.model import exposure_hold
    Rs = torch.full((2, 3, 4, 4), 0.2)
    R = torch.cat([torch.full((1, 3, 4, 4), 0.4), torch.full((1, 3, 4, 4), 0.1)])
    out = exposure_hold(R, Rs)                                                          # grey: luma = the grey value -> scaled to mean 0.2 each
    assert float((out - 0.2).abs().max()) < 1e-5
    R2 = torch.rand(2, 3, 8, 8) * 0.5 + 0.25                                            # same mean luma as R_start after the step (no clipping here)
    Rs2 = torch.rand(2, 3, 8, 8) * 0.5 + 0.25
    o = exposure_hold(R2, Rs2)
    from phase6.model import luma_bt601
    if float(o.max()) < 1.0:
        assert float((luma_bt601(o).mean(dim=(1, 2, 3)) - luma_bt601(Rs2).mean(dim=(1, 2, 3))).abs().max()) < 1e-5
    assert float(o.min()) >= 0.0 and float(o.max()) <= 1.0
    # enhance: default "none" is unchanged; "hold" equals exposure_hold(R) of the same forward pass; unknown value is rejected
    x = dark_image(2)
    m0 = Phase6Net(Phase6Config(target="arctan", r_smooth="split", rec_tol=4.0)).eval()
    m1 = Phase6Net(Phase6Config(target="arctan", r_smooth="split", rec_tol=4.0, out_exposure="hold")).eval()
    m1.load_state_dict(m0.state_dict())
    with torch.no_grad():
        out = m0(x)
        assert torch.equal(m0.enhance(x), out["R"].clamp(0, 1))
        assert torch.allclose(m1.enhance(x), exposure_hold(out["R"].clamp(0, 1), out["R_start"]))
    bad = Phase6Net(Phase6Config(target="arctan", out_exposure="x")).eval()
    try:
        bad.enhance(x)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown out_exposure accepted")
    assert Phase6Config().out_exposure == "none"


def test_sc_attention_hand_values_params_start_and_default():
    from phase6.model import SCAttention
    # by hand: zero weights -> both sigmoids = 0.5 -> out = x * 0.25 ; the parameter count of one block is C*(C/4)*2 + C/4 + C + 49*C + 1
    a = SCAttention(8, 0.01)
    for q in a.parameters():
        torch.nn.init.zeros_(q)
    x = torch.randn(2, 8, 5, 6)
    assert torch.allclose(a(x), x * 0.25, atol=1e-6)
    assert sum(q.numel() for q in SCAttention(48, 0.01).parameters()) == 48 * 12 * 2 + 12 + 48 + 49 * 48 + 1
    # the network: parameter count = default + the blocks at 12/24/48 channels (3 levels) + one more at 48 (after the bottleneck); default unchanged
    base = sum(q.numel() for q in Phase6Net(Phase6Config()).parameters())
    assert base == 128_872
    att = sum(q.numel() for q in Phase6Net(Phase6Config(attention="sc")).parameters())
    blk = lambda c: c * (c // 4) * 2 + c // 4 + c + 49 * c + 1
    assert att == base + blk(12) + blk(24) + blk(48) + blk(48), att
    # a fresh model with attention still outputs exactly R_start (last conv zero-init) and works at an odd size
    x = dark_image(2)
    m = Phase6Net(Phase6Config(target="arctan", attention="sc")).eval()
    with torch.no_grad():
        out = m(x)
    assert torch.equal(out["R"], out["R_start"].clamp(0, 1))
    try:
        Phase6Net(Phase6Config(attention="x"))
    except ValueError:
        pass
    else:
        raise AssertionError("unknown attention accepted")
    assert Phase6Config().attention == "none"


def test_coherence_gate_values_switch_default_and_balance():
    from phase6.losses import structure_coherence
    g = torch.Generator().manual_seed(3)
    xs = torch.arange(64.0).view(1, 1, 1, 64).expand(1, 1, 64, 64)
    stripes = 0.5 + 0.1 * torch.sin(0.6 * xs)
    noise = 0.5 + 0.02 * torch.randn(1, 1, 64, 64, generator=g)
    floor = torch.full((1, 1, 64, 64), 0.02)
    c_st, c_no = structure_coherence(stripes, floor).mean(), structure_coherence(noise, floor).mean()
    assert float(c_st) > 0.7 and float(c_no) < 0.2, (float(c_st), float(c_no))          # one direction -> high; noise -> low
    assert float(structure_coherence(stripes, torch.full_like(floor, 10.0)).max()) < 0.01   # gradient energy far below the floor -> nothing trusted
    assert float(structure_coherence(stripes, floor).max()) <= 1.0
    # gate off = the original form exactly; gate on: the luma smoothing is weaker (a <= 1) and the chroma part is unchanged
    base = dict(target="arctan", r_smooth="split", rec_tol=4.0)
    x = dark_image(2); cfg0 = Phase6Config(**base); cfg1 = Phase6Config(**base, smooth_gate="coherence")
    st = build_start(x, cfg0)
    R = (st["R_start"] + 0.02 * torch.randn(st["R_start"].shape, generator=g)).clamp(0, 1)
    l0, l1 = float(loss_R_smooth(R, cfg0, st)), float(loss_R_smooth(R, cfg1, st))
    assert l1 < l0 and l1 > 0, (l0, l1)
    assert Phase6Config().smooth_gate == "none" and Phase6Config().gate_sigma == 2.0
    # the gate carries no gradient of its own: the gradient w.r.t. R exists, is finite, and the gate does not depend on R
    Rg = R.clone().requires_grad_(True)
    loss_R_smooth(Rg, cfg1, st).backward()
    assert torch.isfinite(Rg.grad).all() and float(Rg.grad.abs().sum()) > 0
    for bad in (dict(base, smooth_gate="x"), dict(target="arctan", r_smooth="tanh_tv", rec_tol=4.0, smooth_gate="coherence")):
        try:
            loss_R_smooth(R, Phase6Config(**bad), st)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")
    # w4 (rule 8b) is recomputed from the gated L4 and stays finite and positive
    cfg2 = Phase6Config(**base, smooth_gate="coherence")
    assert set_w4(x, cfg2, verbose=False) > 0 and math.isfinite(cfg2.w4)


def test_noise_consistency_loss_noise_weight_rule_and_default():
    from phase6.balance import set_w7
    from phase6.losses import loss_consist
    from phase6.model import forward_for_loss
    from phase6.prep import add_consist_noise
    # loss: hand value, target detached, zero when equal
    a = torch.tensor([[[[0.5, 0.2]]]]); b = torch.tensor([[[[0.4, 0.5]]]], requires_grad=True)
    t = torch.tensor([[[[0.5, 0.2]]]], requires_grad=True)
    v = loss_consist(b, t); assert abs(float(v) - 0.5 * (0.1 + 0.3)) < 1e-7
    v.backward(); assert t.grad is None or float(t.grad.abs().sum()) == 0.0 and b.grad is not None
    assert float(loss_consist(a, a)) == 0.0
    # noise: repeatable with a seed, clamped, level ~ sigma_hat, signal-dependent grows with the pixel value, gauss does not
    x = torch.rand(2, 3, 64, 64) * 0.3 + 0.2
    sig = torch.tensor([0.02, 0.05])
    n1 = add_consist_noise(x, sig, "signal", torch.Generator().manual_seed(1)); n2 = add_consist_noise(x, sig, "signal", torch.Generator().manual_seed(1))
    assert torch.equal(n1, n2) and float(n1.min()) >= 0.0 and float(n1.max()) <= 1.0
    d = (n1 - x)
    assert abs(float(d[0].std()) / 0.02 - 1.0) < 0.35 and abs(float(d[1].std()) / 0.05 - 1.0) < 0.35, (float(d[0].std()), float(d[1].std()))
    hi, lo = x > x.median(), x <= x.median()
    assert float(d[hi].std()) > float(d[lo].std())
    dg = add_consist_noise(x, sig, "gauss", torch.Generator().manual_seed(1)) - x
    assert abs(float(dg[hi].std()) / float(dg[lo].std()) - 1.0) < 0.1
    try:
        add_consist_noise(x, sig, "poisson")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown noise mode accepted")
    # in the loss: off by default (no L7, no extra forward); on needs w7 and the noisy pass; the weight rule gives a finite positive number
    base = dict(target="arctan", r_smooth="split", rec_tol=4.0)
    cfg = Phase6Config(**base, consist=True)
    assert Phase6Config().consist is False and Phase6Config().w7 is None and Phase6Config().consist_noise == "signal"
    xi = dark_image(2); model = Phase6Net(cfg)
    out = forward_for_loss(model, xi, torch.Generator().manual_seed(0))
    assert "R_consist" in out and "R_consist" not in forward_for_loss(Phase6Net(Phase6Config(**base)), xi)
    set_w4(xi, cfg, verbose=False)
    try:
        total_loss(out, xi, cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("consist without w7 accepted")
    w7 = set_w7(xi, cfg, verbose=False)
    assert w7 > 0 and math.isfinite(w7)
    terms = total_loss(out, xi, cfg)
    assert "L7" in terms and float(terms["L7"]) > 0 and math.isfinite(float(terms["L_total"]))
    terms["L_total"].backward()                                          # gradient reaches the network through the noisy pass
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    try:
        total_loss(model(xi), xi, cfg)                                   # without the noisy pass it must refuse
    except ValueError:
        pass
    else:
        raise AssertionError("consist without R_consist accepted")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
