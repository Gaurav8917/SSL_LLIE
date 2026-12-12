"""Checks of the v4 rules that can be tested numerically. Run from the repo root:  python -m phase5.tests.test_phase5"""
import torch

from phase5.config import Phase5Config
from phase5.init_decomp import analytic_start
from phase5.losses import Phase5Loss, make_views, noise_weight, weighted_tv
from phase5.model import Phase5Net, project
from phase5.losses import xexp_smoothness, base_anchor_terms, chroma_loss, dark_area_tv, gaussian_blur, white_patch_loss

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


def test_three_filter_start_exact_and_in_range():
    cfg = Phase5Config(init="three_filter", wls_iters=40)
    x = edge_image()
    r, l = analytic_start(x, "three_filter", cfg.eps_L, cfg.r_max, cfg)
    assert l.min() >= cfg.eps_L - 1e-7 and l.max() <= 1.0 + 1e-7
    assert torch.allclose(r * l, x, atol=1e-6), (r * l - x).abs().max()
    try:
        analytic_start(x, "three_filter", cfg.eps_L, cfg.r_max)
    except ValueError:
        return
    raise AssertionError("three_filter without cfg must raise")


def test_filters_basic_properties():
    from phase5.filters import bilateral, multiscale_gaussian, wls, wls_residual
    c = torch.full((2, 1, 24, 24), 0.4)
    assert torch.allclose(wls(c, 1.0, 1.2, 1e-4, 0.01, 20), c, atol=1e-5)          # constant stays constant
    assert torch.allclose(bilateral(c, 3, 2.0, 0.1), c, atol=1e-6)
    assert torch.allclose(multiscale_gaussian(c, (1.0, 2.0, 4.0)), c, atol=1e-5)
    step = torch.zeros(1, 1, 32, 32)
    step[..., 16:] = 0.8
    step = step + 0.1                                                               # edge 0.1 | 0.9
    for out in (wls(step, 1.0, 1.2, 1e-4, 0.01, 60), bilateral(step, 4, 2.0, 0.1)):
        assert out[..., 8].mean() < 0.2 and out[..., 24].mean() > 0.8, "edge must be kept"   # edge-preserving
    # WLS: CG solves its own linear system (relative residual small)
    g = torch.rand(2, 1, 32, 32) * 0.8 + 0.1
    u = wls(g, 1.0, 1.2, 1e-4, 0.01, 200)
    assert wls_residual(u, g, wls.last_apply).max() < 1e-3
    # all three are averages of the input: output stays inside [min, max] (up to CG error for WLS)
    assert bilateral(g, 3, 2.0, 0.1).min() >= g.min() - 1e-6 and bilateral(g, 3, 2.0, 0.1).max() <= g.max() + 1e-6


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
    BASE = Phase5Config.from_preset("s2unet_anchors")
    from config import get_config                       # basepaper/config.py (basepaper is first on sys.path)
    from s2unet.losses import S2UNetLoss
    base_cfg = get_config()
    c = base_cfg.loss
    assert (BASE.w_il, BASE.lambda_entropy, BASE.lambda_ls, BASE.theta, BASE.he_bins, BASE.omega_mid, BASE.omega_final) == \
        (c.mu, c.lambda1, c.lambda3, c.theta, c.he_bins, c.omega_intermediate, c.omega_final), "weights differ from basepaper"
    I = torch.rand(2, 3, 16, 16) ** 2
    net = Phase5Net(BASE)
    with torch.no_grad():
        out = net(I + 0.01 * torch.randn_like(I))
        he = __import__("s2unet.losses", fromlist=["x"]).histogram_equalize(I.amax(1, keepdim=True), BASE.he_bins)
        il, ent, ls = base_anchor_terms(out, I, he, BASE)
        stages = out["states"][1:]
        ref = S2UNetLoss(base_cfg).uf_loss({"i_l": I, "i_n": I, "r_stages": [r for r, _ in stages],
                                            "l_l_stages": [l for _, l in stages], "l_n_stages": [l for _, l in stages]})
    # the base code sums the two images (here identical), so L_il and L_s are doubled; L_Rm contains lambda_1
    assert torch.allclose(2 * il, ref["L_il"], atol=1e-6)
    assert torch.allclose(BASE.lambda_entropy * ent, ref["L_Rm"], atol=1e-6)
    assert torch.allclose(2 * BASE.lambda_ls * ls, ref["L_s"], atol=1e-6)


def _fake_out(L_list, R_list):
    states = list(zip(R_list, L_list))
    return {"R": R_list[-1], "L": L_list[-1], "states": states}


def test_white_patch_loss_value():
    from s2unet.losses import max_rgb
    I = torch.rand(2, 3, 64, 64) ** 2
    ref = max_rgb(I)
    R = [torch.ones_like(I)] * 4
    zero = white_patch_loss(_fake_out([ref] * 4, R), I, CFG)
    assert zero.item() < 1e-12, zero.item()
    off = white_patch_loss(_fake_out([ref + 0.1] * 4, R), I, CFG)       # every stage off by 0.1: sum_k omega_k * 0.01
    assert abs(off.item() - (0.3 + 0.3 + 1.0) * 0.01) < 1e-6, off.item()   # start state (k = 0) is not used


def test_chroma_loss_value_and_mask():
    I = torch.zeros(1, 3, 32, 32)
    I[:, 0], I[:, 1], I[:, 2] = 0.2, 0.1, 0.05                         # flat colour: mask is 1 everywhere
    assert chroma_loss(I * 1.5, I, CFG).item() < 1e-5                   # brightness change does not matter
    swapped = I[:, [2, 1, 0]]                                           # (0.05, 0.1, 0.2) / 0.35 against (0.2, 0.1) / 0.35
    expect = (abs(0.05 / 0.35 - 0.2 / 0.35) + 0.0) / 2.0
    assert abs(chroma_loss(swapped, I, CFG).item() - expect) < 1e-4
    dark = torch.full((1, 3, 32, 32), 0.01)                             # blurred sum 0.03 < 0.05: mask 0, loss 0
    assert chroma_loss(swapped * 0.1, dark, CFG).item() == 0.0
    edge = torch.zeros(1, 3, 32, 32)
    edge[..., :16] = 0.8
    edge[..., 16:] = 0.05                                               # strong edge: masked out near the edge only
    assert chroma_loss(edge[:, [2, 1, 0]], edge, CFG).item() >= 0.0
    k = gaussian_blur(torch.ones(1, 1, 20, 20), 2.0)
    assert torch.allclose(k, torch.ones_like(k), atol=1e-5), "blur must keep a constant image constant"


def test_dark_area_tv_matches_stage_sum():
    R = [torch.rand(2, 3, 16, 16) for _ in range(4)]
    L = [torch.rand(2, 1, 16, 16) * 0.9 + 0.05 for _ in range(4)]
    out = _fake_out(L, R)
    ref = sum(w * weighted_tv(R[k], noise_weight(R[k], L[k], CFG)) for k, w in zip((1, 2, 3), (0.3, 0.3, 1.0)))
    assert torch.allclose(dark_area_tv(out, CFG), ref, atol=1e-7)
    flat = _fake_out(L, [torch.full((2, 3, 16, 16), 0.5)] * 4)
    assert dark_area_tv(flat, CFG).item() == 0.0


def test_v5_loss_set_and_gradients():
    cfg = Phase5Config.from_preset("v5")
    assert (cfg.w_wp, cfg.w_chroma, cfg.w_tvk, cfg.w_tv, cfg.w_il, cfg.lambda_entropy) == (1.0, 0.1, 0.05, 0.0, 0.0, 0.0)
    old = Phase5Config.from_preset("s2unet_anchors")
    assert (old.w_wp, old.w_chroma, old.w_tvk, old.w_tv, old.w_il, old.lambda_entropy) == (0.0, 0.0, 0.0, 0.1, 0.01, 0.15)
    net, crit = Phase5Net(cfg), Phase5Loss(cfg)
    I = torch.rand(2, 3, 64, 64) ** 2
    v1, v2 = make_views(I, cfg)
    terms = crit(net(v1), net(v2), I)
    for key in ("L_wp", "L_chroma", "L_Rtv"):
        assert key in terms and torch.isfinite(terms[key]), key
    terms["L_total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


# ---------------------------------------------------------------- helper maps, ELLIE, C2 enhancer, selection
def test_helper_maps_and_ellie():
    from phase5.maps import N_HELPER, ellie_map, helper_maps
    x = torch.rand(2, 3, 24, 24)
    h = helper_maps(x, CFG)
    assert h.shape == (2, N_HELPER, 24, 24) and torch.isfinite(h).all() and not h.requires_grad
    v = torch.full((1, 1, 16, 16), 0.2)                 # flat V: E^L = 0.2, beta = 0.8, M = log2(0.8 / (0.2 + eps) + 1)
    expect = torch.log2(torch.tensor(0.8 / (0.2 + CFG.ellie_eps) + 1.0))
    assert torch.allclose(ellie_map(v, CFG), expect.expand_as(v), atol=1e-3)
    dark = torch.full((1, 1, 16, 16), 0.05)
    bright = torch.full((1, 1, 16, 16), 0.9)
    assert ellie_map(dark, CFG).mean() > 1.0 > ellie_map(bright, CFG).mean()      # M > 1 = under-exposed


def test_helpers_keep_exact_start():
    cfg = Phase5Config(helpers="multinex_ellie", init="three_filter", wls_iters=20, enhancer="off")
    net = Phase5Net(cfg)
    x = edge_image()
    out = net(x)
    r0, l0 = out["states"][0]
    r_i, l_i = analytic_start(x, "three_filter", cfg.eps_L, cfg.r_max, cfg)
    assert torch.allclose(r0, r_i, atol=1e-6) and torch.allclose(l0, l_i, atol=1e-6)


def test_pyramid_properties():
    from phase5.enhance import collapse, laplacian_pyramid, pyramid_fuse
    for size in ((33, 47), (32, 32), (17, 9)):
        x = torch.rand(2, 1, *size)
        assert torch.allclose(collapse(laplacian_pyramid(x, 5)), x, atol=1e-5), size       # T4-1
    H = torch.rand(2, 5, 24, 30)
    one = torch.zeros(2, 5, 24, 30)
    one[:, 3] = 1.0
    assert torch.allclose(pyramid_fuse(H, one, 5), H[:, 3:4], atol=1e-5)                    # T4-3: one-hot weight
    X = torch.rand(2, 1, 24, 30)
    w = torch.softmax(torch.randn(2, 5, 24, 30), dim=1)
    assert torch.allclose(pyramid_fuse(X.repeat(1, 5, 1, 1), w, 5), X, atol=1e-5)           # T4-2: equal instances


def test_hypotheses_range_and_prior():
    from phase5.enhance import hypotheses, prior
    L = torch.rand(2, 1, 20, 20) * 0.95 + 0.05
    L[0, :, :, :4] = 0.95                                  # the v4 section 8 case: arctan alone would fall below L
    M = torch.rand(2, 1, 20, 20) * 3
    H = hypotheses(L, M, torch.rand(2, 1, 20, 20), CFG)
    assert (H >= L - 1e-6).all() and (H <= 1.0 + 1e-6).all()
    R = torch.rand(2, 3, 20, 20)
    lp = prior(R, H, M, CFG)
    pi = lp.exp()
    assert torch.allclose(pi.sum(dim=1), torch.ones(2, 20, 20), atol=1e-5)
    assert pi.min() >= CFG.enh_floor / (1 + 5 * CFG.enh_floor) - 1e-6                      # floor after renormalising
    well = prior(R, H, torch.zeros_like(M), CFG).exp()                                     # M = 0: well exposed -> identity rule
    assert well[:, 0].mean() > 0.9, well[:, 0].mean()


def test_enhancer_range_stopgrad_and_zero_init():
    from phase5.enhance import Enhancer, enhancer_loss, prior
    enh = Enhancer(CFG)
    R = (torch.rand(2, 3, 32, 32) * 1.2).requires_grad_(True)
    L = (torch.rand(2, 1, 32, 32) * 0.9 + 0.05).requires_grad_(True)
    d = enh(R, L, 1.0)
    assert (d["L_enh"] <= 1.0 + 1e-6).all() and (d["L_enh"] >= L.detach() - 1e-6).all() and d["img"].min() >= 0 and d["img"].max() <= 1
    enhancer_loss(d, CFG)["L_enh_total"].backward()
    assert R.grad is None and L.grad is None, "no gradient may reach the decomposition"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enh.parameters())
    # zero-init last conv: w = softmax(lambda log pi_hat), i.e. the prior alone
    with torch.no_grad():
        from phase5.maps import ellie_map
        M = ellie_map(L.detach(), CFG)
        lp = prior(R.detach(), d["H"], M, CFG)
        assert torch.allclose(d["w"], torch.softmax(lp, dim=1), atol=1e-5)


def test_enhancer_switch_buffers_and_schedule():
    from phase5.train import enhancer_lambda
    cfg = Phase5Config()
    assert enhancer_lambda(61, cfg) == 1.0 and abs(enhancer_lambda(90, cfg) - 0.2) < 1e-6
    assert abs(enhancer_lambda(75, cfg) - (1.0 - 0.8 * 14 / 29)) < 1e-6 and abs(enhancer_lambda(120, cfg) - 0.2) < 1e-6
    net = Phase5Net(cfg)
    x = torch.rand(1, 3, 32, 32)
    before = net.enhance(x)
    assert torch.allclose(before, net(x)["R"].clamp(0, 1))                  # inactive: output is R_T
    net.set_enhancer(True, 0.5)
    net2 = Phase5Net(cfg)
    net2.load_state_dict(net.state_dict())                                  # active flag and lambda travel with the checkpoint
    assert net2.enh_active and abs(float(net2.enh_lambda) - 0.5) < 1e-6
    assert net2.enhance(x).shape == x.shape


def test_validation_loss_label_free_and_deterministic():
    from phase5.train import validation_loss
    cfg = Phase5Config()
    net, crit = Phase5Net(cfg), Phase5Loss(cfg)
    ds = [{"low": torch.rand(3, 32, 32) ** 2} for _ in range(3)]            # no reference image anywhere
    a = validation_loss(net, crit, ds, cfg, torch.device("cpu"))
    b = validation_loss(net, crit, ds, cfg, torch.device("cpu"))
    assert a == b and a > 0

def test_decomposition_init_same_with_and_without_enhancer():
    torch.manual_seed(42)
    a = Phase5Net(Phase5Config(enhancer="off"))
    torch.manual_seed(42)
    b = Phase5Net(Phase5Config(enhancer="on"))
    sa, sb = a.state_dict(), b.state_dict()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k

def test_xexp_smoothness_properties():
    cfg = Phase5Config(tv_form="xexp")
    flat = torch.full((1, 3, 32, 32), 0.4)
    assert xexp_smoothness(flat, cfg).item() == 0.0                         # flat: x = 0
    # the function f(x) = x exp(-lambda x): decreasing x lowers the loss below 1/lambda, increasing x lowers it above 1/lambda
    lam = cfg.tv_xexp_lambda
    f = lambda v: v * torch.exp(-lam * v)
    lo, hi = torch.tensor(0.2), torch.tensor(0.9)
    assert f(lo * 0.5) < f(lo) and f(hi * 1.2) < f(hi) and f(torch.tensor(1.0 / lam)) > f(lo) and f(torch.tensor(1.0 / lam)) > f(hi)
    # W carries no gradient: the function's gradient must equal the gradient of a reference where W is a hand-built CONSTANT
    from phase5.losses import _local_norm
    import torch.nn.functional as _F
    R = torch.rand(1, 3, 24, 24, requires_grad=True)
    xexp_smoothness(R, cfg).backward()
    g_fn = R.grad.clone()
    assert torch.isfinite(g_fn).all() and g_fn.abs().sum() > 0
    R2 = R.detach().clone().requires_grad_(True)
    Rs = _F.avg_pool2d(R2.detach(), cfg.tv_mean_k, 1, cfg.tv_mean_k // 2, count_include_pad=False)
    wx = _local_norm((Rs[..., :, 1:] - Rs[..., :, :-1]).abs(), cfg.tv_norm_k)               # constants
    wy = _local_norm((Rs[..., 1:, :] - Rs[..., :-1, :]).abs(), cfg.tv_norm_k)
    x = wx * _local_norm((R2[..., :, 1:] - R2[..., :, :-1]).abs(), cfg.tv_norm_k)
    y = wy * _local_norm((R2[..., 1:, :] - R2[..., :-1, :]).abs(), cfg.tv_norm_k)
    (torch.mean(x * torch.exp(-cfg.tv_xexp_lambda * x)) + torch.mean(y * torch.exp(-cfg.tv_xexp_lambda * y))).backward()
    assert torch.allclose(g_fn, R2.grad, atol=1e-7)
    # the same reference WITHOUT the detach on W gives a different gradient (so the check above can fail)
    R3 = R.detach().clone().requires_grad_(True)
    Rs3 = _F.avg_pool2d(R3, cfg.tv_mean_k, 1, cfg.tv_mean_k // 2, count_include_pad=False)
    wx3 = _local_norm((Rs3[..., :, 1:] - Rs3[..., :, :-1]).abs(), cfg.tv_norm_k)
    wy3 = _local_norm((Rs3[..., 1:, :] - Rs3[..., :-1, :]).abs(), cfg.tv_norm_k)
    x3 = wx3 * _local_norm((R3[..., :, 1:] - R3[..., :, :-1]).abs(), cfg.tv_norm_k)
    y3 = wy3 * _local_norm((R3[..., 1:, :] - R3[..., :-1, :]).abs(), cfg.tv_norm_k)
    (torch.mean(x3 * torch.exp(-cfg.tv_xexp_lambda * x3)) + torch.mean(y3 * torch.exp(-cfg.tv_xexp_lambda * y3))).backward()
    assert not torch.allclose(g_fn, R3.grad, atol=1e-7)
    # near-flat input must not give huge gradients (eps of the normalisation)
    flat = (0.4 + 1e-6 * torch.rand(1, 3, 24, 24)).requires_grad_(True)
    xexp_smoothness(flat, cfg).backward()
    assert flat.grad.abs().max() < 10.0, flat.grad.abs().max()
    try:
        xexp_smoothness(torch.rand(1, 3, 16, 16), Phase5Config(tv_form="xexp", tv_norm_k=6))
    except ValueError:
        pass
    else:
        raise AssertionError("even window size must raise")


def test_tv_form_switch():
    old = Phase5Config()
    assert old.tv_form == "tv"                                              # default unchanged (Version A)
    cfg = Phase5Config(tv_form="xexp")
    R = [torch.rand(2, 3, 20, 20) for _ in range(4)]
    L = [torch.rand(2, 1, 20, 20) * 0.9 + 0.05 for _ in range(4)]
    out = _fake_out(L, R)
    ref = sum(w * xexp_smoothness(R[k], cfg) for k, w in zip((1, 2, 3), (0.3, 0.3, 1.0)))
    assert torch.allclose(dark_area_tv(out, cfg), ref, atol=1e-7)
    assert not torch.allclose(dark_area_tv(out, cfg), dark_area_tv(out, old))
    try:
        dark_area_tv(out, Phase5Config(tv_form="bad"))
    except ValueError:
        pass
    else:
        raise AssertionError("unknown tv_form must raise")
    net, crit = Phase5Net(cfg), Phase5Loss(cfg)                             # trains end to end
    I = torch.rand(2, 3, 64, 64) ** 2
    v1, v2 = make_views(I, cfg)
    t = crit(net(v1), net(v2), I)
    t["L_total"].backward()
    assert torch.isfinite(t["L_Rtv"]) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
