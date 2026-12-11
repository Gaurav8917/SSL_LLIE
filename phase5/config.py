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
    w_tv: float = 0.1                   # [interim]
    w_pen: float = 0.1                  # [interim] penalty on R above 1 (v4 decision 2); its form is not given
    rec_all_states: bool = True         # [interim] reconstruction at the start and after every stage (as S2UNet)

    def to_dict(self):
        return asdict(self)
