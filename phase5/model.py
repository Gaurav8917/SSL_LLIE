"""Phase 5 decomposition network (v4 sections 2 and 3).

One network is applied to ONE view at a time (shared weights across views):
    start   (R_0, L_0) = ( Pi[0, R_max]( R_init + d_R tanh(z_R) ),  Pi[eps_L, 1]( L_init * exp(d_L tanh(z_L)) ) )
            z_R, z_L come from branches whose last convolution is zero-initialised  ->  (R_0, L_0) = (R_init, L_init)
            exactly at initialisation, including boundary pixels (v4 section 2).
    stage t R <- R + tau_R[t] * ( (L I + eps R) / (L^2 + eps) - R )           damped per-pixel least squares (v4 section 3)
            R <- Pi[0, R_max]( R-Prox_t(R) )
            L <- L + tau_L[t] * ( (sum_c R_c I_c + eps L) / (sum_c R_c^2 + eps) - L )
            L <- Pi[eps_L, 1]( L-Prox_t(L) )
tau are one learnable scalar per stage and variable (2T in all), kept in (0, 1) by a sigmoid.
"""
import torch
import torch.nn as nn

from . import _BASE  # noqa: F401  (puts ablation/ on sys.path)
from s2unet.attention import ReflectanceChannelAttention, ReflectanceSpatialAttention  # noqa: E402
from s2unet.proximal import IlluminationProx, ReflectanceProx  # noqa: E402

from .config import Phase5Config
from .enhance import Enhancer
from .init_decomp import analytic_start
from .maps import N_HELPER, helper_maps


def project(x: torch.Tensor, lo: float, hi: float, mode: str) -> torch.Tensor:
    """Pi_[lo, hi]. Forward value is always the clamp. mode 'hard': plain clamp. 'straight_through': gradient 1 everywhere."""
    c = x.clamp(lo, hi)
    if mode == "hard":
        return c
    if mode == "straight_through":
        return c.detach() + (x - x.detach())      # forward value is exactly the clamp, gradient is identity
    raise ValueError(f"unknown projection: {mode!r}")


class _Branch(nn.Module):
    """Predicts the two signed residual codes z_R (3 ch) and z_L (1 ch). No final activation, last convs zero-init."""

    def __init__(self, c: int, reduction: int, slope: float, in_ch: int = 3):
        super().__init__()
        act = lambda: nn.LeakyReLU(slope, inplace=True)
        self.conv1 = nn.Sequential(nn.Conv2d(in_ch, c, 3, padding=1), act())
        self.ca = ReflectanceChannelAttention(c, reduction, slope)
        self.conv2 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), act())
        self.sa = ReflectanceSpatialAttention(7)
        self.head_r = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), act(), nn.Conv2d(c, 3, 1))
        self.head_l = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), act(), nn.Conv2d(c, 1, 1))
        self.head_r[-1].is_last_conv = True
        self.head_l[-1].is_last_conv = True

    def forward(self, x):
        f = self.sa(self.conv2(self.ca(self.conv1(x))))
        return self.head_r(f), self.head_l(f)


class Phase5Net(nn.Module):
    def __init__(self, cfg: Phase5Config = None):
        super().__init__()
        cfg = cfg or Phase5Config()
        self.cfg = cfg
        c, T = cfg.base_channels, cfg.num_stages
        n_in = 3 + (N_HELPER if cfg.helpers == "multinex_ellie" else 0)
        self.branch = _Branch(c, cfg.attn_reduction, cfg.leaky_slope, n_in)
        self.register_buffer("enh_on", torch.zeros(()))          # 1 once the enhancer is active (saved with the checkpoint)
        self.register_buffer("enh_lambda", torch.ones(()))       # prior strength lambda(t) (saved: it changes the output)
        self.r_prox = nn.ModuleList([ReflectanceProx(3, c, cfg.attn_reduction, 7, cfg.leaky_slope) for _ in range(T)])
        self.l_prox = nn.ModuleList([IlluminationProx(1, c, 2, 5, cfg.leaky_slope) for _ in range(T)])
        logit = torch.log(torch.tensor(cfg.tau_init) / (1.0 - torch.tensor(cfg.tau_init)))
        self.tau_r_logit = nn.Parameter(logit.repeat(T))
        self.tau_l_logit = nn.Parameter(logit.repeat(T))
        self.apply(self._init_weights)
        # built LAST so that the random draws of the decomposition weights are the same with or without the enhancer
        self.enh = Enhancer(cfg) if cfg.enhancer == "on" else None

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if getattr(m, "is_last_conv", False):
                nn.init.zeros_(m.weight)
            else:
                nn.init.kaiming_normal_(m.weight, a=self.cfg.leaky_slope, mode="fan_in", nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    @property
    def tau_r(self):
        return torch.sigmoid(self.tau_r_logit)

    @property
    def tau_l(self):
        return torch.sigmoid(self.tau_l_logit)

    @staticmethod
    def _outside(x, lo, hi):
        """(fraction below lo, fraction above hi) of the values before the projection."""
        return (x < lo).float().mean(), (x > hi).float().mean()

    def forward(self, view: torch.Tensor):
        """view: (B, 3, H, W) as seen by the network (I + n in training, I at test).

        Returns dict: R, L (final), states [(R_0, L_0), (R_1, L_1), ...] and the fraction of values pushed outside each
        bound by the projection (v4 section 2): clip_R_lo / clip_R_hi / clip_L_lo / clip_L_hi (mean over the start and
        all stages) and clip_R_start / clip_L_start (start only, both bounds together; the signal for tuning d_R, d_L).
        """
        cfg = self.cfg
        eps, eps_L, r_max = cfg.damping_eps, cfg.eps_L, cfg.r_max
        r_init, l_init = analytic_start(view, cfg.init, eps_L, r_max, cfg)
        if cfg.helpers == "multinex_ellie":
            z_r, z_l = self.branch(torch.cat([view, helper_maps(view, cfg)], dim=1))
        elif cfg.helpers == "none":
            z_r, z_l = self.branch(view)
        else:
            raise ValueError(f"unknown helpers: {cfg.helpers!r}")
        r_pre = r_init + cfg.d_R * torch.tanh(z_r)
        l_pre = l_init * torch.exp(cfg.d_L * torch.tanh(z_l))
        cr, cl = [self._outside(r_pre, 0.0, r_max)], [self._outside(l_pre, eps_L, 1.0)]
        clip_r_start, clip_l_start = sum(cr[0]), sum(cl[0])
        R, L = project(r_pre, 0.0, r_max, cfg.projection), project(l_pre, eps_L, 1.0, cfg.projection)
        states = [(R, L)]
        tau_r, tau_l = self.tau_r, self.tau_l
        for t in range(cfg.num_stages):
            r_star = (L * view + eps * R) / (L * L + eps)                         # exact minimiser, fixed L
            R = R + tau_r[t] * (r_star - R)
            r_pre = self.r_prox[t](R)
            cr.append(self._outside(r_pre, 0.0, r_max))
            R = project(r_pre, 0.0, r_max, cfg.projection)
            l_star = ((R * view).sum(1, keepdim=True) + eps * L) / ((R * R).sum(1, keepdim=True) + eps)  # fixed R
            L = L + tau_l[t] * (l_star - L)
            l_pre = self.l_prox[t](L)
            cl.append(self._outside(l_pre, eps_L, 1.0))
            L = project(l_pre, eps_L, 1.0, cfg.projection)
            states.append((R, L))
        cr, cl = torch.stack([torch.stack(a) for a in cr]), torch.stack([torch.stack(a) for a in cl])  # (1+T, 2)
        return {"R": R, "L": L, "states": states,
                "clip_R_lo": cr[:, 0].mean(), "clip_R_hi": cr[:, 1].mean(),
                "clip_L_lo": cl[:, 0].mean(), "clip_L_hi": cl[:, 1].mean(),
                "clip_R_start": clip_r_start, "clip_L_start": clip_l_start}

    @property
    def enh_active(self) -> bool:
        return self.enh is not None and bool(self.enh_on.item() > 0.5)

    def set_enhancer(self, active: bool, lam: float):
        self.enh_on.fill_(1.0 if active else 0.0)
        self.enh_lambda.fill_(lam)

    def run_enhancer(self, out):
        """C2 on a decomposition output (gradient-free towards the decomposition)."""
        return self.enh(out["R"], out["L"], float(self.enh_lambda.item()))

    @torch.no_grad()
    def enhance(self, x: torch.Tensor) -> torch.Tensor:
        """Test path: the image itself is the view. Before the enhancer is active: R_T clipped to [0, 1].
        After: clip(R_T * L_enh, 0, 1)."""
        out = self.forward(x)
        if self.enh_active:
            return self.run_enhancer(out)["img"]
        return out["R"].clamp(0.0, 1.0)
