"""All settings of the model in one place. Same names as fixing_model_phase/config.py plus two new ones (fill_sigma, anchor_blur).
Values marked FIXED are the final design of this folder and are not exposed on the command line."""
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class Config:
    # ---- start state (Route A): input -> L0, sigma_hat, L_s, F, R = I / L_s, R_start, L_start ----
    eps_div: float = 1e-4         # floor in the divisions I / L0 and L0 / F
    sigma_k: float = 4.0          # bilateral range width: sigma_r = sigma_k * sigma_hat
    sigma_r_min: float = 1e-4     # sigma_r is never below this (avoids exp(-d^2 / 0))
    bil_radius: int = 4           # bilateral window radius (pixels)
    bil_sigma_s: float = 2.0      # bilateral spatial width (pixels)
    psi_base: float = 10.0        # constant in psi = psi_base + (1 - Imean) / Imean (Singh and Bhandari 2025)
    target: str = "arctan"        # FIXED: F = (2/pi) * atan(psi * L_s)
    fill_sigma: float = 2.0       # pure black pixels (L0 < eps_div) get the colour of their neighbours: Gaussian sigma of that fill
    # ---- network: small U-Net, last convolution zero-initialised ----
    base_ch: int = 12             # channels at the first level (then 24, 48)
    levels: int = 3               # U-Net levels
    res_per_level: int = 1        # residual blocks per encoder level
    res_bottleneck: int = 1       # residual blocks in the bottleneck
    slope: float = 0.1            # LeakyReLU slope
    # ---- losses ----
    w1: float = 1.0               # L1 reconstruction  |R*L - I|, errors below rec_tol * sigma_hat cost nothing
    w2: float = 0.15              # L2 anchor          |blur(max_c R) - F|
    anchor_blur: int = 9          # L2 compares the max channel of R AFTER a mean filter of this size, so texture in R is not pulled to the smooth F (0 = old L2, no filter)
    w3: float = 0.1               # L3 smoothness of L (edge-aware)
    theta: float = 0.1            # edge weight exp(-theta * |grad R|) inside L3
    w3_mean_k: int = 5            # mean filter on R before its gradient in L3
    detach_w3: bool = True        # the L3 edge weight sends no gradient into R
    r_smooth_c: float = 4.0       # noise band c = r_smooth_c * sigma_hat * F / L0 used by L4 and L5
    rec_tol: Optional[float] = 4.0   # L1 tolerance in units of sigma_hat
    r_smooth: str = "split"       # FIXED: L4 = TV of the two chroma channels + tanh-TV of the luma
    edge_keep: bool = True        # FIXED: L5 (keep the strong luma edges of R_start) is on
    w4: Optional[float] = None    # L4 weight; None = set once from the start-state gradients (balance.set_w4), then fixed
    w5: Optional[float] = None    # L5 weight; None = set once (balance.set_w5), then fixed
    balance_ratio: float = 1.0    # w4 is set so that w4*|grad L4| = ratio * w3*|grad L3| at the start state
    balance_images: int = 32      # number of training images used to set w4 and w5
    # ---- output step (not used in training) ----
    out_exposure: str = "hold"    # FIXED: scale R so its mean luma equals the mean luma of R_start

    def to_dict(self):
        return asdict(self)
