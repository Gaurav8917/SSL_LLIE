"""Settings of the Phase 5 decomposition.

Every value is tagged:
  [v4]      stated in the v4 proposal.
  [interim] NOT stated in v4 (v4 defers it to v3, which was not available); a placeholder chosen
            here so that training can run. Replace it when v3 is available.
"""
from dataclasses import dataclass, asdict


@dataclass
class Phase5Config:
    # ---- architecture
    num_stages: int = 3                 # [interim] same T as S2UNet; v4 only says "2T = 6 scalars for T = 3" (3)
    base_channels: int = 32             # [interim] S2UNet value
    attn_reduction: int = 4             # [interim] S2UNet value
    leaky_slope: float = 0.01           # [interim] S2UNet value
    # ---- exact start and bounds (v4 section 2)
    init: str = "interim_maxrgb"        # [interim] v4 uses the v3 three-filter start, which is not defined in v4
    eps_L: float = 0.05                 # [interim] lower bound of L; v4: "L_init in [eps_L, 1]", value is in v3
    r_max: float = 2.0                  # [v4] "R in [0, 2]" (section 11, decision 2)
    d_L: float = 1.0                    # [interim] v4: ablation d_L in {0.5, 1, 2}; default is the middle value
    d_R: float = 1.0                    # [interim] same
    projection: str = "straight_through"   # [interim] gradient of the projections Pi: "hard" = plain clamp (zero gradient outside the
                                          # bounds, a saturated state can never recover); "straight_through" = clamp in the forward
                                          # pass, identity in the backward pass. v4 does not say; the S2UNet base code has no clamp.
    # ---- three-filter start (init = "three_filter"). The plan gives the filters but NO numeric settings: all [interim],
    #      not tuned. v4 says they are chosen once before any ablation and then fixed.
    wls_lambda: float = 1.0             # [interim] Farbman default
    wls_alpha: float = 1.2              # [interim] Farbman default
    wls_eps: float = 1e-4               # [interim] Farbman default
    wls_guide_offset: float = 0.01      # [interim] guide = log(maxRGB + offset)
    wls_iters: int = 100                # [interim] fixed CG steps; relative residual about 1e-2 at 256x256 (60 steps gave 6e-2)
    bil_radius: int = 4                 # [interim] window (2r+1)^2 = 9x9
    bil_sigma_s: float = 2.0            # [interim]
    bil_sigma_r: float = 0.1            # [interim]
    gauss_s1: float = 2.0               # [interim] three scales, weights 1/3 each (plan Eqs. 9-11)
    gauss_s2: float = 8.0               # [interim]
    gauss_s3: float = 32.0              # [interim]
    # ---- Version B: paper-style reflectance smoothing (Zhang et al. 2021, arXiv 2103.00832, Eq. 7-8). The paper does not
    #      give these numbers in the main text: all [interim].
    tv_form: str = "tv"                 # "tv" = noise-weighted L1 TV (Version A, default) | "xexp" = x*exp(-lambda x) form of the paper
    tv_xexp_lambda: float = 2.0         # [interim] lambda of x*exp(-lambda x); the loss peaks at x = 1/lambda (here 0.5)
    tv_mean_k: int = 5                  # [interim] mean-filter size G(.) for the weight W = N(|grad G(R)|)
    tv_norm_k: int = 7                  # [interim] window of the local normalisation N (local min-max, output in [0, 1])
    # ---- helper maps (network input) and C2 enhancement. Defaults keep the tested behaviour: helpers off; the enhancer is built
    #      but only trained from epoch `enh_start` (user's step 10: epoch 61).
    helpers: str = "none"               # "none" | "multinex_ellie" (10 extra input channels to the first branch)
    ellie_eps: float = 1e-3             # [interim] eps in M = log2(beta/(E^L + eps) + 1)
    enhancer: str = "on"                # "on" | "off"
    enh_start: int = 61                 # [user step 10] enhancer joins at this epoch (1-based)
    enh_lambda_start: float = 1.0       # [v4 section 7] prior strength 1 -> 0.2 over epochs 61-90, then fixed
    enh_lambda_end: float = 0.2
    enh_lambda_epochs: int = 30
    enh_channels: int = 16              # [interim] width of the small weighting network
    enh_levels: int = 5                 # [saliency plan] pyramid levels
    enh_floor: float = 0.02             # [v4 section 7]
    enh_rho: float = 0.05               # [v4 section 8]
    enh_gain_sigma: float = 0.1         # [v4 section 7] g(x) = sigmoid((1 - M)/0.1)
    wl_sigma: float = 0.2               # [v4 section 7]
    wc_sigma: float = 2.0               # [v4 section 7]
    ws_sigma: float = 5.0               # [v4 section 7]
    le_iters: int = 4                   # [interim] Zero-DCE curve iterations for H_4
    w_enh_exp: float = 1.0              # [interim] label-free enhancer loss (v4 gives none)
    enh_exp_target: float = 0.5         # [interim]
    enh_exp_patch: int = 16             # [interim]
    w_enh_tv: float = 0.1               # [interim]
    # ---- damped updates (v4 section 3)
    damping_eps: float = 1e-4           # [v4] epsilon = 1e-4
    tau_init: float = 0.5               # [interim] v4: per-stage learnable scalar in (0, 1] by a sigmoid; init not given
    # ---- views (v4 section 1)
    poisson_scale: float = 1000.0       # [v4] s = 1000 (S2UNet Eq. 9)
    clamp_noisy: bool = False           # [interim] S2UNet default
    clean_view_prob: float = 0.0        # [v4] ablation D8-t uses p = 0.3; default 0 = always noisy views
    # ---- noise-weighted TV (v4 section 4)
    tv_a: float = 1e-3                  # [v4] a = 1/s
    tv_b: float = (1.0 / 255.0) ** 2 / 12.0   # [v4] 8-bit quantisation variance, about 1.3e-6
    tv_eps: float = 1e-4                # [interim] v4 writes "+ eps" in the weight without a value; reuses damping_eps
    tv_weight: str = "detached_per_channel"   # [v4] default; ablation rows: uniform | one_minus_L | unit_reflectance
    tv_kappa: float = 1.0               # [interim] exponent of the (1 - L)^kappa ablation row; value not given in v4
    # ---- loss weights: v4 gives none
    w_rec: float = 1.0                  # [interim]
    w_cons: float = 1.0                 # [interim]
    w_tv: float = 0.0                   # [interim] TV on the final R only (v4 form). 0 in the v5 loss set, where L_Rtv below replaces it
    w_pen: float = 0.1                  # [interim] penalty on R above 1 (v4 decision 2); its form is not given
    # ---- anchor terms taken from the S2UNet base code (basepaper/s2unet/losses.py, Eq. 14-17), values from basepaper/config.py.
    #      v4 does not mention them; they are what keeps the R/L brightness split fixed (without them the loss only asks R*L = I).
    #      Set a weight to 0 to switch a term off.
    w_il: float = 0.0                   # [base, 0.01 in preset s2unet_anchors; off in v5 where the white-patch anchor replaces it] mu, L_il Eq. 17: final L close to max-RGB of the original image
    lambda_entropy: float = 0.0         # [base, 0.15 in preset s2unet_anchors; off in v5 (not in the v5 loss list)] lambda_1, Eq. 15: max channel of R close to histogram-equalised max-RGB
    lambda_ls: float = 0.1              # [base] lambda_3, Eq. 16: edge-aware smoothness of L
    theta: float = 0.1                  # [base] theta of Eq. 16
    he_bins: int = 256                  # [base]
    omega_mid: float = 0.3              # [base] omega_k for k < T
    omega_final: float = 1.0            # [base] omega_k for k = T
    # ---- v5 plan terms (formulas given by the user from the v5 plan; weights from the same message)
    w_wp: float = 1.0                   # [v5] D2 white-patch anchor weight
    wp_kernel: int = 32                 # [v5] average pooling kernel
    wp_stride: int = 16                 # [v5] average pooling stride
    w_chroma: float = 0.1               # [v5] D8 chroma anchor weight
    chroma_sigma: float = 2.0           # [v5] Gaussian blur sigma G_sigma
    chroma_min_sum: float = 0.05        # [v5 plan default, to be confirmed] mask: blurred sum of channels above this
    chroma_max_grad: float = 0.02       # [v5 plan default, to be confirmed] mask: gradient magnitude of blurred Y709 below this
    w_tvk: float = 0.05                 # [v5] section 3.5 / D6: dark-area denoising weight (L_Rtv, all stages k >= 1)
    loss_set: str = "v5"                # which preset the weights came from (record only; see PRESETS)
    # ---- gain view / equivariance (v4 section 6). The loss formulas are v4; G and the mask m_eq are in v3 (not available)
    w_eq: float = 0.0                   # [interim] weight of the gain-view loss; 0 = off (default: G and m_eq are not in v4, untested)
    gain_min: float = 0.3               # [interim] G(x) in [gain_min, 1]: darkening only (v4 decision 4)
    gain_grid: int = 4                  # [interim] G = bilinear upsampling of a gain_grid x gain_grid random grid (smooth, spatial, 1 channel)
    eq_min_valid: float = 0.05          # [v4] images with fewer than 5% valid pixels are skipped for this loss
    rec_all_states: bool = True         # [interim] reconstruction at the start and after every stage (as S2UNet)

    @classmethod
    def from_preset(cls, name: str, **overrides):
        """Config with the loss weights of a named loss set; `overrides` win over the preset."""
        kw = dict(PRESETS[name])
        kw.update(overrides)
        return cls(loss_set=name, **kw)

    def to_dict(self):
        return asdict(self)


# Loss sets. "v5": reconstruction, two-view consistency, L smoothness (S2UNet Eq. 16), white-patch anchor, chroma anchor,
# dark-area denoising TV over all stages. "s2unet_anchors": the previous default (fea338f): final-R TV, L_il, entropy anchor.
PRESETS = {
    "v5": dict(w_wp=1.0, w_chroma=0.1, w_tvk=0.05, w_tv=0.0, w_il=0.0, lambda_entropy=0.0),
    "s2unet_anchors": dict(w_wp=0.0, w_chroma=0.0, w_tvk=0.0, w_tv=0.1, w_il=0.01, lambda_entropy=0.15),
}
