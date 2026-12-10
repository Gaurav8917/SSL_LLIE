"""
S2UNet: the full network.

Paper: Sec. III-C (overall architecture, Fig. 2), Sec. III-B (optimisation
model and update rule, Eq. 3-7), Algorithm 1.

Data flow, exactly as Fig. 2 and Algorithm 1 define it:

    I_l  --gamma-->  I_n                                      (Eq. 8)
    I_l,n = P(s I_l)/s ,  I_n,n = P(s I_n)/s                  (Eq. 9)
    [R_l0, L_l0] = G_ID(I_l,n) ,  [R_n0, L_n0] = G_ID(I_n,n)  (Alg. 1 line 3)
    R, L_l, L_n  = G_UF(R_l0, L_l0, L_n0)                     (Alg. 1 line 4)

R_n0 is produced but is NOT passed to the unfolding module; Algorithm 1 line 4
takes only R_l0, L_l0 and L_n0, and Fig. 2's caption says the UF module
"iteratively optimizes the shared reflectance R_l,0 and independent
illumination L_l,0 and L_n,0".  R_n0 exists solely for the consistency loss
L_con = ||R_l0 - R_n0||_1 of Eq. (12).

The enhanced output is the refined reflectance R (Sec. III-C: "we use the
refined reflectance R as our final enhancement result").
"""

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .degradation import build_training_inputs, gamma_correct, make_aux
from .id_module import InitialDecomposition
from .analytic_illum import MODES as ANALYTIC_L_MODES, analytic_illumination
from .priors import COL_CH, LUM_CH, colour_stack, luminance_stack
from .proximal import IlluminationProx, ReflectanceProx
from .checkerboard import n2n_sample3, n2n_subsample, pad_even
from .noise_estimator import NoiseEstimator


def _inverse_softplus(value: float) -> float:
    """x such that softplus(x) == value."""
    return float(torch.log(torch.expm1(torch.tensor(float(value)))))


# --------------------------------------------------------------------------- #
# Gradient-descent steps of Eq. (7)
# --------------------------------------------------------------------------- #
def grad_reflectance(r, l_l, l_n, i_l, i_n):
    """grad f(R_{k-1}) of Eq. (7):

        L_l,k-1 * (R_k-1 * L_l,k-1 - I_l) + L_n,k-1 * (R_k-1 * L_n,k-1 - I_n)

    Shapes: R and I are (B, 3, H, W); L is (B, 1, H, W) and broadcasts over the
    colour channels, so the result is (B, 3, H, W), the shape of R.
    """
    return l_l * (r * l_l - i_l) + l_n * (r * l_n - i_n)


def illumination_update(l, r, i, step):
    """One gradient-descent step on an illumination, Eq. (5) / Eq. (6):

        L' = mean_c [ L - step * R * (R * L - I) ]

    R, I are (B, 3, H, W) and L is (B, 1, H, W), so the bracket is a
    three-channel tensor; the mean over the colour channels brings it back to
    the single channel that L lives in.  Note that the reduction is a MEAN, not
    a sum; a sum would be the exact derivative with respect to a broadcast
    single-channel L, and the two differ only by the constant factor 3, which
    the learnable step size absorbs.
    """
    return (l - step * (r * (r * l - i))).mean(dim=1, keepdim=True)


# --------------------------------------------------------------------------- #
# One unfolding stage
# --------------------------------------------------------------------------- #
class UnfoldingStage(nn.Module):
    """One stage of the UF module.  Paper Sec. III-E and Fig. 2.

    Fig. 2's caption: "The process first updates the shared reflectance R_l,k,
    then updates both illuminations L_l,k and L_n,k based on the updated
    R_l,k."  Each variable follows Eq. (7): one gradient-descent step with a
    learnable step size, then the corresponding proximal network.
    """

    def __init__(self, image_channels: int, illum_channels: int,
                 base_channels: int, attn_reduction: int,
                 refl_spatial_kernel: int, illum_prox_kernel: int,
                 illum_prox_blocks: int, leaky_slope: float,
                 step_size_init: float, gain_cond: bool = False,
                 curve_iters: int = 0, global_lprox: bool = False,
                 use_priors: bool = False):
        super().__init__()
        self.gain_cond = gain_cond

        self.r_prox = ReflectanceProx(
            image_channels=image_channels, base_channels=base_channels,
            reduction=attn_reduction, spatial_kernel=refl_spatial_kernel,
            leaky_slope=leaky_slope, gain_cond=gain_cond,
            curve_iters=curve_iters, prior_ch=(COL_CH if use_priors else 0),
        )
        self.l_l_prox = IlluminationProx(
            illum_channels=illum_channels, base_channels=base_channels,
            num_blocks=illum_prox_blocks, kernel_size=illum_prox_kernel,
            leaky_slope=leaky_slope, global_ctx=global_lprox,
            prior_ch=(LUM_CH if use_priors else 0),
        )
        self.l_n_prox = IlluminationProx(
            illum_channels=illum_channels, base_channels=base_channels,
            num_blocks=illum_prox_blocks, kernel_size=illum_prox_kernel,
            leaky_slope=leaky_slope, global_ctx=global_lprox,
            prior_ch=(LUM_CH if use_priors else 0),
        )

        # lambda_k of Eq. (7): one learnable step size per variable per stage.
        # Stored through a softplus so the step size can never become negative;
        # the raw parameter is initialised so that softplus(raw) = init.
        raw = _inverse_softplus(step_size_init)
        self.step_r_raw = nn.Parameter(torch.tensor(raw))
        self.step_l_l_raw = nn.Parameter(torch.tensor(raw))
        self.step_l_n_raw = nn.Parameter(torch.tensor(raw))

    @property
    def step_r(self):
        return F.softplus(self.step_r_raw)

    @property
    def step_l_l(self):
        return F.softplus(self.step_l_l_raw)

    @property
    def step_l_n(self):
        return F.softplus(self.step_l_n_raw)

    def forward(self, r, l_l, l_n, i_l, i_n, pri=None):
        # pri: None, or (colour stack of I_l, luminance stack of I_l, luminance stack of I_n)
        # --- shared reflectance: R-GD then R-Prox -------------------------- #
        r_half = r - self.step_r * grad_reflectance(r, l_l, l_n, i_l, i_n)
        gain = None
        if self.gain_cond:
            # Noise gain of R = I / L is 1 / L.  Bounded map in (0, 1]:
            # 0.05 / (L + 0.05)  ->  0.5 at L = 0.05, 0.09 at L = 0.5.
            gain = 0.05 / (l_l.detach() + 0.05)
        r_new = self.r_prox(r_half, gain, prior=None if pri is None else pri[0])

        # --- illuminations, both based on the updated reflectance ---------- #
        l_l_half = illumination_update(l_l, r_new, i_l, self.step_l_l)
        l_n_half = illumination_update(l_n, r_new, i_n, self.step_l_n)

        l_l_new = self.l_l_prox(l_l_half, prior=None if pri is None else pri[1])
        l_n_new = self.l_n_prox(l_n_half, prior=None if pri is None else pri[2])

        return r_new, l_l_new, l_n_new


# --------------------------------------------------------------------------- #
# Full network
# --------------------------------------------------------------------------- #
class S2UNet(nn.Module):
    """Self-Supervised Unfolding Network with Shared Reflectance Learning."""

    def __init__(self, cfg=None):
        super().__init__()
        if cfg is None:                      # avoid a circular import at load
            from config import get_config
            cfg = get_config()

        self.cfg = cfg
        m, d = cfg.model, cfg.degradation
        self.gamma = d.gamma
        self.use_gamma_auxiliary = d.use_gamma_auxiliary
        self.aux_mode = getattr(d, "aux_mode", "gamma")
        self.poisson_scale = d.poisson_scale
        self.clamp_noisy = d.clamp_noisy
        self.num_stages = m.num_stages
        self.zero_init_last = m.zero_init_last

        # GAP flags (read from cfg.degradation; absent -> baseline S2UNet).
        # use_checkerboard : GAP-M1, three-view Neighbor2Neighbor sampling
        #                    instead of gamma + Poisson.  (Name kept for old
        #                    configs; it no longer does a checkerboard average.)
        # use_noise_estimator : GAP-A2, requires use_checkerboard.
        # n2n_reg_weight   : Neighbor2Neighbor regulariser weight (M1 only).
        self.use_checkerboard = bool(getattr(d, "use_checkerboard", False))
        # GAP-M1b: keep the paper's gamma brightness difference between the two
        # branches while still training against a held-out view.
        self.use_gamma_views = bool(getattr(d, "use_gamma_views", False))
        if self.use_gamma_views and not self.use_checkerboard:
            raise ValueError("use_gamma_views needs use_checkerboard=True.")
        self.use_noise_estimator = bool(getattr(d, "use_noise_estimator", False))
        self.noise_weight = getattr(d, "noise_weight", 0.5)
        self.n2n_reg_weight = float(getattr(d, "n2n_reg_weight", 1.0))
        if self.use_noise_estimator and not self.use_checkerboard:
            raise ValueError(
                "use_noise_estimator needs use_checkerboard=True: the noise "
                "estimator is trained on the cross-view residual, which only "
                "exists in the three-view mode.")
        self.gap_flags = {
            "use_checkerboard": self.use_checkerboard,
            "use_noise_estimator": self.use_noise_estimator,
            "noise_weight": self.noise_weight,
            "n2n_reg_weight": self.n2n_reg_weight,
            "use_gamma_auxiliary": self.use_gamma_auxiliary,
            "use_gamma_views": self.use_gamma_views,
        }

        # GAP-A2 sub-network (built only when enabled, so params and the
        # original checkpoint are untouched in the baseline configuration).
        if self.use_noise_estimator:
            self.noise_est = NoiseEstimator(m.image_channels, m.base_channels)

        # One ID module, applied to both images (Alg. 1 line 3, Fig. 2
        # "Share weights").
        # Ablation A7 (NOT IN PAPER): analytic L0 replaces the learned illumination head.
        self.analytic_L = str(getattr(m, "analytic_L", "") or "")
        if self.analytic_L not in ANALYTIC_L_MODES:
            raise ValueError(f"analytic_L must be one of {ANALYTIC_L_MODES}, got {self.analytic_L!r}")
        self.wavelet_level = int(getattr(m, "wavelet_level", 3))
        self.analytic_L_floor = float(getattr(m, "analytic_L_floor", 0.05))
        self.id_module = InitialDecomposition(
            image_channels=m.image_channels, base_channels=m.base_channels,
            illum_channels=m.illum_channels, spatial_kernel=m.id_spatial_kernel,
            reduction=m.attn_reduction, leaky_slope=m.leaky_slope,
            learn_illumination=not self.analytic_L,
        )

        # Ablation A6 (NOT IN PAPER): Multinex prior maps as extra inputs of the proximal nets.
        self.use_priors = bool(getattr(m, "use_priors", False))

        # T unfolding stages, each with its own proximal networks and step
        # sizes (Fig. 2 draws Stage 1 ... Stage T with no weight sharing mark).
        self.stages = nn.ModuleList([
            UnfoldingStage(
                image_channels=m.image_channels,
                illum_channels=m.illum_channels,
                base_channels=m.base_channels,
                attn_reduction=m.attn_reduction,
                refl_spatial_kernel=m.refl_spatial_kernel,
                illum_prox_kernel=m.illum_prox_kernel,
                illum_prox_blocks=m.illum_prox_blocks,
                leaky_slope=m.leaky_slope,
                step_size_init=m.step_size_init,
                gain_cond=bool(getattr(m, "use_gain_cond", False)),
                curve_iters=int(getattr(m, "curve_iters", 0)),
                global_lprox=bool(getattr(m, "use_global_lprox", False)),
                use_priors=self.use_priors,
            )
            for _ in range(m.num_stages)
        ])

        self.apply(self._init_weights)

        # id_head_bias_patch: the ID module's two output convolutions end in a
        # ReLU; a zero bias leaves ~half their units dead at init and they
        # never recover. A small positive bias keeps them alive.
        nn.init.constant_(self.id_module.reflectance_head[2].bias, 0.1)
        if self.id_module.learn_illumination:
            nn.init.constant_(self.id_module.illumination_head[2].bias, 0.1)

    # ---------------------------------------------------------------- init --
    def _init_weights(self, module):
        """Sec. IV-A1: "network parameters are initialized using the Kaiming
        normal method".

        One addition: the final convolution of every residual branch is
        initialised to zero, so each proximal network starts as the identity
        map and the unfolding begins from the ID module's decomposition.  Those
        convolutions are the ones tagged `is_last_conv`, a tag the authors'
        released network code sets on exactly these layers.  Without it the
        ReLU that closes each residual branch can zero the illumination in the
        first few optimiser steps and never recover.  See EXPLANATION.txt 6.3.
        """
        slope = self.cfg.model.leaky_slope
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if getattr(module, "is_last_conv", False) and self.zero_init_last:
                nn.init.zeros_(module.weight)
            else:
                nn.init.kaiming_normal_(module.weight, a=slope,
                                        mode="fan_in",
                                        nonlinearity="leaky_relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------- unfold ---
    def _unfold(self, i_l: torch.Tensor, i_n: torch.Tensor,
                x_l: torch.Tensor, x_n: torch.Tensor) -> Dict[str, object]:
        """ID module + unfolding (Alg. 1 lines 3-4).

        i_l, i_n : observations used by the gradient-descent steps.
        x_l, x_n : inputs of the (weight-shared) ID module.
        """
        r_l0, l_l0 = self.id_module(x_l)
        r_n0, l_n0 = self.id_module(x_n)
        if self.analytic_L:  # A7: analytic L0 from the same inputs the ID module sees
            l_l0 = analytic_illumination(x_l, self.analytic_L, self.wavelet_level, self.analytic_L_floor)
            l_n0 = analytic_illumination(x_n, self.analytic_L, self.wavelet_level, self.analytic_L_floor)

        r, l_l, l_n = r_l0, l_l0, l_n0
        r_stages: List[torch.Tensor] = []
        l_l_stages: List[torch.Tensor] = []
        l_n_stages: List[torch.Tensor] = []
        # A6: prior maps from the ID-module inputs (noisy in training, the image itself at test).
        pri = None
        if self.use_priors:
            pri = (colour_stack(x_l), luminance_stack(x_l), luminance_stack(x_n))
        for stage in self.stages:
            r, l_l, l_n = stage(r, l_l, l_n, i_l, i_n, pri)
            r_stages.append(r)
            l_l_stages.append(l_l)
            l_n_stages.append(l_n)

        return {
            "i_l": i_l, "i_n": i_n,              # observations
            "i_l_n": x_l, "i_n_n": x_n,          # ID-module inputs
            "r_l0": r_l0, "r_n0": r_n0,
            "l_l0": l_l0, "l_n0": l_n0,
            "r_stages": r_stages,
            "l_l_stages": l_l_stages,
            "l_n_stages": l_n_stages,
            "enhanced": r,                       # R_T, the enhanced image
            "illum_low": l_l,
            "illum_aux": l_n,
        }

    # ------------------------------------------------------------- forward --
    def forward(self, low_light: torch.Tensor,
                inject_noise: bool = True) -> Dict[str, object]:
        """Run the full pipeline.

        inject_noise=True  -> training path.
            baseline : gamma auxiliary + Poisson (paper, Alg. 1 lines 1-2).
            GAP-M1   : three views v0, v1, v2 are sampled from the 2x2 cells of
                       the input.  v0 and v1 are the two inputs; v2 is the
                       TARGET (out["tgt_l"] = out["tgt_n"] = v2) and never
                       enters any data-fidelity step, so the cross-view
                       reconstruction losses cannot be satisfied by copying
                       noise.  Training runs at half resolution.
        inject_noise=False -> test path, full resolution, always safe to use
            (also in GAP-M1 mode): both observations are the input itself.
        """
        if not inject_noise:
            i_l = low_light
            if self.use_gamma_views or (not self.use_checkerboard
                                        and self.use_gamma_auxiliary):
                i_n = make_aux(i_l, self.gamma, self.aux_mode)
            else:
                i_n = i_l
            return self._unfold(i_l, i_n, i_l, i_n)

        if not self.use_checkerboard:
            i_l, i_n, i_l_n, i_n_n = build_training_inputs(
                low_light, self.gamma, self.poisson_scale, self.clamp_noisy,
                self.use_gamma_auxiliary, self.aux_mode)
            return self._unfold(i_l, i_n, i_l_n, i_n_n)

        # ---- GAP-M1 training path ---------------------------------------- #
        y = pad_even(low_light)
        (v0, v1, v2), order = n2n_sample3(y)
        if self.use_gamma_views:
            # Branch l: observation v0, target v2.  Branch n: observation
            # v1**g, target v2**g.  L_l / L_n = v2**(1-g) pins the scale of
            # reflectance/illumination, the equation plain three-view drops.
            i_l, i_n = v0, gamma_correct(v1, self.gamma)
            t_l, t_n = v2, gamma_correct(v2, self.gamma)
        else:
            i_l, i_n = v0, v1
            t_l, t_n = v2, v2

        out = self._unfold(i_l, i_n, i_l, i_n)
        out["tgt_l"] = t_l
        out["tgt_n"] = t_n
        out["ref"] = 0.5 * (v0 + v1)             # less noisy reference of the scene
        out["n2n_order"] = order                 # cell index used for each view

        if self.use_noise_estimator:             # GAP-A2
            out["logvar_l"] = self.noise_est(i_l)
            out["logvar_n"] = self.noise_est(i_n)

        if self.n2n_reg_weight > 0:
            # Neighbor2Neighbor regulariser: the two sub-sampled views differ in
            # signal as well as noise; correct the cross-view residual by the
            # same difference measured on the full-resolution reconstruction.
            with torch.no_grad():
                y_n = gamma_correct(y, self.gamma) if self.use_gamma_views else y
                full = self._unfold(y, y_n, y, y_n)
                p_full = full["r_stages"][-1] * full["l_l_stages"][-1]
                out["p_ref_in"] = 0.5 * (n2n_subsample(p_full, order, 0)
                                         + n2n_subsample(p_full, order, 1))
                out["p_ref_tgt"] = n2n_subsample(p_full, order, 2)
        return out

    # ----------------------------------------------------------- inference --
    @torch.no_grad()
    def enhance(self, low_light: torch.Tensor,
                clamp: bool = True) -> torch.Tensor:
        """Enhanced image only; full resolution, no noise injection.

        Works for every mode (baseline and GAP-M1/A2) and any H, W.
        """
        out = self.forward(low_light, inject_noise=False)["enhanced"]
        return torch.clamp(out, 0.0, 1.0) if clamp else out
