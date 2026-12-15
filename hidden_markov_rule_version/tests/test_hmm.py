"""Checks of the HMRF rule. Run from the repo root:  python -m hidden_markov_rule_version.tests.test_hmm"""
import torch

from hidden_markov_rule_version.balance import set_w4, set_w5
from hidden_markov_rule_version.config import Phase6Config
from hidden_markov_rule_version.hmm import hmm_structure_posterior
from hidden_markov_rule_version.losses import loss_edge_keep, loss_R_smooth, total_loss
from hidden_markov_rule_version.model import Phase6Net, forward_for_loss

torch.manual_seed(0)


def noisy_edge_image(h=64, w=64, sig=0.02, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.full((1, 1, h, w), 0.3)
    y[..., :, w // 2:] = 0.7                                   # one strong vertical edge
    return (y + sig * torch.randn(y.shape, generator=g)), sig


def test_pure_noise_gives_low_posterior():
    y = 0.4 + 0.02 * torch.randn(2, 1, 64, 64, generator=torch.Generator().manual_seed(1))
    q, p = hmm_structure_posterior(y, torch.full_like(y, 0.02))
    assert q.mean() < 0.05, float(q.mean())
    assert (p["mu"] >= 4.0).all()


def test_edge_is_structure_and_flat_is_not():
    y, s = noisy_edge_image()
    q, _ = hmm_structure_posterior(y, torch.full_like(y, s))
    edge = q[..., 8:56, 31:33].mean()
    flat = torch.cat([q[..., :, 2:20], q[..., :, 44:62]], dim=-1).mean()
    assert edge > 0.9 and flat < 0.1, (float(edge), float(flat))


def test_markov_prior_cleans_isolated_pixels():
    y, s = noisy_edge_image(sig=0.02)
    n = torch.full_like(y, s)
    q0, _ = hmm_structure_posterior(y, n, beta=0.0)
    q1, _ = hmm_structure_posterior(y, n, beta=1.0)
    flat = lambda q: torch.cat([q[..., :, 2:20], q[..., :, 44:62]], dim=-1)
    assert flat(q1).mean() <= flat(q0).mean() + 1e-6


def test_output_range_shape_and_no_grad():
    y = torch.rand(3, 1, 20, 24)
    q, p = hmm_structure_posterior(y, torch.full_like(y, 0.05))
    assert q.shape == y.shape and q.min() >= 0 and q.max() <= 1 and not q.requires_grad
    assert p["pi"].shape == (3,) and p["mu"].shape == (3,)


def dark_image(b=2, h=48, w=64, sig=0.006, seed=1):
    g = torch.Generator().manual_seed(seed)
    base = torch.full((h, w), 0.03)
    base[:, 32:] = 0.15
    col = torch.tensor([1.0, 0.8, 0.6]).view(3, 1, 1)
    x = (base.unsqueeze(0) * col).unsqueeze(0).repeat(b, 1, 1, 1)
    return (x + sig * torch.randn(x.shape, generator=g)).clamp(0, 1)


def test_defaults_are_unchanged_and_switches_run():
    img = dark_image()
    base = Phase6Config(r_smooth="split", target="arctan", w4=1.0, w5=1.0, edge_keep=True)
    hmm = Phase6Config(**{**base.to_dict(), "smooth_gate": "hmm", "edge_mask": "hmm"})
    m = Phase6Net(base)
    out = m(img)
    a = float(loss_R_smooth(out["R"], base, dict(out)))
    b = float(loss_R_smooth(out["R"], hmm, dict(out)))
    assert a > 0 and b > 0 and b <= a + 1e-9, (a, b)             # the gate only lowers the weight of the smoothing term
    assert torch.isfinite(loss_edge_keep(out["R"], hmm, dict(out)))
    assert float(loss_edge_keep(out["R"], hmm, dict(out))) == 0.0   # at the start state the edge-keep term is exactly 0


def test_balance_and_training_step_with_hmm():
    img = dark_image(b=4)
    cfg = Phase6Config(r_smooth="split", target="arctan", smooth_gate="hmm", edge_keep=True, edge_mask="hmm")
    set_w4(img, cfg, verbose=False)
    set_w5(img, cfg, verbose=False)
    assert cfg.w4 > 0 and cfg.w5 > 0
    model = Phase6Net(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    t = total_loss(forward_for_loss(model, img), img, cfg)
    opt.zero_grad()
    t["L_total"].backward()
    opt.step()
    assert torch.isfinite(t["L_total"])
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_unknown_edge_mask_rejected():
    img = dark_image()
    cfg = Phase6Config(edge_keep=True, edge_mask="nope", w4=1.0, w5=1.0, r_smooth="split")
    out = Phase6Net(cfg)(img)
    try:
        loss_edge_keep(out["R"], cfg, out)
    except ValueError:
        return
    raise AssertionError("edge_mask 'nope' was accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
