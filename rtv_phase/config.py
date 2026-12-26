"""All settings of rtv_phase in one place (none of them is fitted on reference images)."""
from dataclasses import asdict, dataclass                      # dataclass = simple settings container
from typing import Optional                                    # marks values that are filled in during training


@dataclass
class Config:
    # ---- static RTV (same values as the MATLAB test) ----
    rtv_lambda: float = 0.01          # smoothing strength
    rtv_sigma: float = 3.0            # window (pixels) that tells texture from edges
    rtv_iters: int = 4                # reweighting rounds; the window halves after each
    rtv_eps: float = 1e-3             # avoids division by zero in the window term
    rtv_eps_s: float = 0.02           # avoids division by zero in the pixel term
    norm_quantile: float = 0.995      # dark image is scaled by this brightness before RTV (RTV depends on scale)
    cg_tol: float = 1e-5              # stop when the solver's running residual is this small
    cg_max: int = 500                 # most solver steps per round
    # ---- decomposition ----
    l_floor: float = 1.0 / 255        # illumination is never below one 8-bit step
    r_max: float = 4.0                # upper limit of reflectance (NOT 1: bright texture must survive)
    # ---- brightness target ----
    target: str = "stable"            # "stable" (geometric-mean formula) or "old" (baseline formula)
    target_eps: float = 1.0 / 255     # keeps the logarithm finite at black pixels
    psi_base: float = 10.0            # constant of the old formula (Singh and Bhandari 2025)
    c_target: Optional[float] = None  # constant of the stable formula, set once from training images
    eps_div: float = 1e-4             # floor for divisions
    # ---- U-Net (same as baseline) ----
    base_ch: int = 12                 # channels at the first level
    levels: int = 3                   # U-Net levels
    res_per_level: int = 1            # residual blocks per level
    res_bottleneck: int = 1           # residual blocks in the middle
    slope: float = 0.1                # LeakyReLU slope
    # ---- five losses (same as baseline) ----
    w1: float = 1.0                   # reconstruction weight
    w2: float = 0.15                  # brightness anchor weight
    anchor: str = "pixel"             # loss 2: "pixel" (old), "none" (removed) or "patch"
    anchor_patch: int = 8             # patch size in pixels for "patch"
    w3: float = 0.1                   # illumination smoothness weight
    theta: float = 0.1                # edge weight inside the illumination smoothness
    w3_mean_k: int = 5                # mean filter before that edge weight
    detach_w3: bool = True            # that edge weight gets no gradient
    r_smooth_c: float = 4.0           # noise band used by losses 4 and 5
    rec_tol: Optional[float] = 4.0    # reconstruction errors below this many noise levels are free
    r_smooth: str = "split"           # chroma TV + luma tanh-TV
    edge_keep: bool = True            # loss 5 is on
    w4: Optional[float] = None        # set once from gradients
    w5: Optional[float] = None        # set once from gradients
    balance_ratio: float = 1.0        # pull of loss 4 relative to loss 3
    balance_images: int = 32          # training images used to set w4 and w5

    def to_dict(self):
        return asdict(self)           # for saving to JSON
