"""Checks of the v4 rules that can be tested numerically. Run from the repo root:  python -m phase5.tests.test_phase5"""
import torch

from phase5.config import Phase5Config
from phase5.init_decomp import analytic_start
from phase5.losses import Phase5Loss, make_views, noise_weight, weighted_tv
from phase5.model import Phase5Net, project
from phase5.losses import base_anchor_terms

torch.manual_seed(0)
CFG = Phase5Config()


def edge_image():
    x = torch.rand(2, 3, 16, 16) ** 3
    x[0, :, 0, 0] = 0.0                      # black pixel: R_init = 0
    x[0, :, 0, 1] = 1.0                      # white pixel: L_init = 1
    x[0, :, 0, 2] = CFG.eps_L * 0.5          # darker than eps_L: L_init = eps_L
    x[1, 0, 1, 1], x[1, 1, 1, 1], x[1, 2, 1, 1] = 0.9, 0.0, 0.0   # one-channel pixel
    return x


def test_exact_start_and_bounds():
    x = edge_image()
    r, l = analytic_start(x, CFG.init, CFG.eps_L, CFG.r_max)
    assert torch.allclose(r * l, x, atol=1e-7), "R_init * L_init != I"
    assert l.min() >= CFG.eps_L and l.max() <= 1.0 and r.min() >= 0 and r.max() <= CFG.r_max
    net = Phase5Net(CFG).eval()
    with torch.no_grad():
        out = net(x)
    R0, L0 = out["states"][0]                      # zero-initialised last convs -> exact start
    assert torch.equal(R0, r) and torch.equal(L0, l), "(R_0, L_0) != (R_init, L_init) at initialisation"
    assert torch.allclose(R0 * L0, x, atol=1e-7)


def test_damped_updates():
    R_prev, L, I = torch.rand(1000) * 2, torch.rand(1000) * 0.95 + 0.05, torch.rand(1000)
    eps = CFG.damping_eps
    R_star = (L * I + eps * R_prev) / (L * L + eps)
    grad = -(I - R_star * L) * L + eps * (R_star - R_prev)               # d/dR of 1/2(I-RL)^2 + eps/2 (R-R_prev)^2
    assert grad.abs().max() < 1e-5
    Rc, Ic, Lp = torch.rand(1000, 3), torch.rand(1000, 3), torch.rand(1000) * 0.95 + 0.05
    L_star = ((Rc * Ic).sum(1) + eps * Lp) / ((Rc * Rc).sum(1) + eps)
    grad = -((Ic - Rc * L_star[:, None]) * Rc).sum(1) + eps * (L_star - Lp)
    assert grad.abs().max() < 1e-5


def test_fixed_point_on_exact_pair():
    x = edge_image()
    r, l = analytic_start(x, CFG.init, CFG.eps_L, CFG.r_max)
    eps = CFG.damping_eps
    assert torch.allclose((l * x + eps * r) / (l * l + eps), r, atol=1e-6)
    assert torch.allclose(((r * x).sum(1, keepdim=True) + eps * l) / ((r * r).sum(1, keepdim=True) + eps), l, atol=1e-6)


def test_tau_scalars():
    net = Phase5Net(CFG)
    assert net.tau_r.shape == (3,) and net.tau_l.shape == (3,)            # 2T = 6 learnable scalars
    assert ((net.tau_r > 0) & (net.tau_r < 1)).all() and torch.allclose(net.tau_r, torch.full((3,), CFG.tau_init))
    assert net.tau_r_logit.requires_grad and net.tau_l_logit.requires_grad


def test_noise_weight_detached_and_normalised():
    R = torch.rand(2, 3, 8, 8, requires_grad=True)
    L = (torch.rand(2, 1, 8, 8) * 0.9 + 0.05).requires_grad_(True)
    w = noise_weight(R, L, CFG)
    assert not w.requires_grad, "weight must be detached"
    assert torch.allclose(w.mean(dim=(1, 2, 3)), torch.ones(2), atol=1e-5)
    # literal v4 formula with a uniform weight: mean over x, c of (|dx| + |dy|), forward differences, zero at the edge
    dx = torch.zeros_like(R); dy = torch.zeros_like(R)
    dx[..., :, :-1] = (R[..., :, 1:] - R[..., :, :-1]).abs(); dy[..., :-1, :] = (R[..., 1:, :] - R[..., :-1, :]).abs()
    assert torch.allclose(weighted_tv(R, torch.ones_like(R)), (dx + dy).mean(), atol=1e-7)
    # a non-uniform weight enters pixel by pixel, not as one global factor
    wr = torch.rand_like(R)
    assert torch.allclose(weighted_tv(R, wr), (wr * (dx + dy)).mean(), atol=1e-7)
    for mode in ("uniform", "one_minus_L", "unit_reflectance", "detached_per_channel"):
        wm = noise_weight(R, L, Phase5Config(tv_weight=mode))
        assert wm.shape == R.shape and not wm.requires_grad and torch.allclose(wm.mean(dim=(1, 2, 3)), torch.ones(2), atol=1e-5)
    # per-channel weights differ when R differs per channel (not a single scalar per pixel)
    Rc = torch.stack([torch.full((1, 4, 4), 0.1), torch.full((1, 4, 4), 0.5), torch.full((1, 4, 4), 1.0)], 1)
    wc = noise_weight(Rc, torch.full((1, 1, 4, 4), 0.3), CFG)
    assert wc[0, 0].mean() < wc[0, 1].mean() < wc[0, 2].mean()


def test_views_and_target():
    low = torch.rand(4, 3, 32, 32) * 0.2
    v1, v2 = make_views(low, CFG)
    assert not torch.equal(v1, v2) and not torch.equal(v1, low), "views must be independent noisy copies"
    assert (v1 - low).abs().mean() > 0
    cfg = Phase5Config(clean_view_prob=1.0)
    c1, c2 = make_views(low, cfg)
    assert torch.equal(c1, low) and torch.equal(c2, low)
    net, crit = Phase5Net(cfg).eval(), Phase5Loss(cfg)
    with torch.no_grad():
        t = crit(net(c1), net(c2), low)
    assert t["L_rec"] < 1e-6 and t["L_cons"] < 1e-6, "clean views: exact start must reconstruct the ORIGINAL image"
    with torch.no_grad():
        t_noisy = crit(net(v1), net(v2), low)
    assert t_noisy["L_rec"] > 1e-4, "noisy views must be reconstructed to the original I, so the loss is not zero"


def test_gradients_and_clip_stats():
    net, crit = Phase5Net(CFG), Phase5Loss(CFG)
    low = torch.rand(2, 3, 32, 32) * 0.3
    v1, v2 = make_views(low, CFG)
    o1, o2 = net(v1), net(v2)
    t = crit(o1, o2, low)
    t["L_total"].backward()
    for k in ("clip_R_lo", "clip_R_hi", "clip_L_lo", "clip_L_hi", "clip_R_start", "clip_L_start"):
        assert 0.0 <= float(t[k]) <= 1.0, k
    assert net.tau_r_logit.grad is not None and net.tau_l_logit.grad is not None
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())


def test_three_filter_not_silently_replaced():
    try:
        analytic_start(torch.rand(1, 3, 4, 4), "three_filter", 0.05, 2.0)
    except NotImplementedError:
        return
    raise AssertionError("three_filter must raise until v3 section 1 is available")


def test_clip_fraction_per_bound():
    net = Phase5Net(Phase5Config(d_L=2.0, d_R=2.0)).eval()
    for p in net.branch.parameters():
        torch.nn.init.normal_(p, std=0.5)                 # large signed codes push values out of both bounds
    x = torch.rand(1, 3, 16, 16) ** 2
    with torch.no_grad():
        out = net(x)
    z_r, z_l = net.branch(x)
    r_pre = analytic_start(x, "interim_maxrgb", 0.05, 2.0)[0] + 2.0 * torch.tanh(z_r)
    l_pre = analytic_start(x, "interim_maxrgb", 0.05, 2.0)[1] * torch.exp(2.0 * torch.tanh(z_l))
    exp_l = ((l_pre < 0.05).float().mean() + (l_pre > 1.0).float().mean()).item()
    exp_r = ((r_pre < 0.0).float().mean() + (r_pre > 2.0).float().mean()).item()
    assert abs(out["clip_L_start"].item() - exp_l) < 1e-6 and abs(out["clip_R_start"].item() - exp_r) < 1e-6


def test_projection_gradients():
    x = torch.tensor([-1.0, 0.5, 3.0], requires_grad=True)
    for mode, expect in (("hard", [0.0, 1.0, 0.0]), ("straight_through", [1.0, 1.0, 1.0])):
        y = project(x, 0.0, 2.0, mode)
        assert torch.equal(y.detach(), x.detach().clamp(0.0, 2.0)), "forward value must always be the clamp"
        g, = torch.autograd.grad(y.sum(), x)
        assert g.tolist() == expect, (mode, g.tolist())


def test_projection_forward_exact_on_random():
    x = torch.randn(100000) * 2
    assert torch.equal(project(x, 0.0, 2.0, "straight_through"), x.clamp(0.0, 2.0))


def test_base_anchor_terms_match_s2unet_code():
    """The anchor terms must equal what basepaper/s2unet/losses.py computes (same helpers, same weights)."""
    from config import get_config                       # basepaper/config.py (basepaper is first on sys.path)
    from s2unet.losses import S2UNetLoss
    base_cfg = get_config()
    c = base_cfg.loss
    assert (CFG.w_il, CFG.lambda_entropy, CFG.lambda_ls, CFG.theta, CFG.he_bins, CFG.omega_mid, CFG.omega_final) == \
        (c.mu, c.lambda1, c.lambda3, c.theta, c.he_bins, c.omega_intermediate, c.omega_final), "weights differ from basepaper"
    I = torch.rand(2, 3, 16, 16) ** 2
    net = Phase5Net(CFG)
    with torch.no_grad():
        out = net(I + 0.01 * torch.randn_like(I))
        he = __import__("s2unet.losses", fromlist=["x"]).histogram_equalize(I.amax(1, keepdim=True), CFG.he_bins)
        il, ent, ls = base_anchor_terms(out, I, he, CFG)
        stages = out["states"][1:]
        ref = S2UNetLoss(base_cfg).uf_loss({"i_l": I, "i_n": I, "r_stages": [r for r, _ in stages],
                                            "l_l_stages": [l for _, l in stages], "l_n_stages": [l for _, l in stages]})
    # the base code sums the two images (here identical), so L_il and L_s are doubled; L_Rm contains lambda_1
    assert torch.allclose(2 * il, ref["L_il"], atol=1e-6)
    assert torch.allclose(CFG.lambda_entropy * ent, ref["L_Rm"], atol=1e-6)
    assert torch.allclose(2 * CFG.lambda_ls * ls, ref["L_s"], atol=1e-6)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
