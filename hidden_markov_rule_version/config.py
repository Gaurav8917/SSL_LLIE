"""Settings of Phase 6. Every value is marked: [agreed] = decided with the user in the design discussion,
[base] = taken from the verified S2UNet base code, [interim] = a placeholder that has NOT been tuned or verified."""
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class Phase6Config:
    # --- start state (steps 2-7) ---
    eps_div: float = 1e-4        # [agreed: "small epsilon"; value is mine] floor in the divisions I / L0 and L0 / F
    sigma_k: float = 4.0         # [agreed] bilateral range width sigma_r = sigma_k * sigma_hat
    sigma_r_min: float = 1e-4    # [numerical only] floor so sigma_r is never 0 (exp(-d^2 / 0)); not a design value
    bil_radius: int = 4          # [interim, from phase5 config] bilateral window radius
    bil_sigma_s: float = 2.0     # [interim, from phase5 config] bilateral spatial width
    he_bins: int = 256           # [base] histogram equalisation bins
    target: str = "he"           # [switch; "arctan" chosen after the no-training comparison, default kept "he" until confirmed]
                                 # F = HE(L_s)  or  F = (2/pi) * atan(psi * L_s), psi = psi_base + (1 - mean(L0)) / mean(L0)
    psi_base: float = 10.0       # [saliency paper Eq.(8), read from the PDF] the constant in psi
    # --- network 7b (small U-Net with residual blocks, from scratch) ---
    base_ch: int = 12            # [agreed 7b]
    levels: int = 3              # [agreed 7b]
    res_per_level: int = 1       # [agreed 7b]
    res_bottleneck: int = 1      # [agreed 7b]
    slope: float = 0.1           # [interim] LeakyReLU slope
    bot_block: str = "res"       # [switch, default = the agreed design] bottleneck block: "res" (ResBlock) | "kan" (KAN-lite: conv3x3(SiLU(x)) + conv1x1(RBF(tanh(x))))
    kan_grid: int = 5            # [fixed in advance] number of Gaussian bumps per channel in the KAN-lite block, on a fixed grid over [-1, 1]
    attention: str = "none"      # [switch, default off = the agreed design] "sc": simplified spatial-channel attention (7x7 spatial sigmoid map x channel MLP gate, reduction 4, as in the S2UNet ID module) after every encoder level and after the bottleneck
    # --- losses (8a for 1-3, 8b for 4) ---
    w1: float = 1.0              # [base] reconstruction
    w2: float = 0.15             # [base lambda_1] anchor
    w3: float = 0.1              # [base lambda_3] L smoothness
    theta: float = 0.1           # [base] edge weight exp(-theta |grad R|) inside Loss 3
    w3_mean_k: int = 5           # [interim] mean filter on R before its gradient in Loss 3 (same size as Loss 4's)
    detach_w3: bool = True       # [interim, user did not answer] the Loss 3 weight carries no gradient into R
    r_smooth_c: float = 4.0      # [fixed by reasoning, not tuned: the same noise band as sigma_r and detail_k] scale c of r_smooth="tanh_tv", in units of sigma_hat * F / L0
    tv_mean_k: int = 5           # [interim, Version B] Loss 4
    tv_norm_k: int = 7           # [interim, Version B] Loss 4
    tv_xexp_lambda: float = 2.0  # [interim, Version B] Loss 4
    r_smooth: str = "xexp"       # [diagnostic switch; default = the agreed design 2a] form of Loss 4: "xexp" | "tv" (plain total variation of R)
                                 # | "tanh_tv": mean(c * tanh(|dR| / c)) for dx and dy, c = r_smooth_c * sigma_hat * F / L0 per pixel (detached)
                                 # | "split": plain TV of the two chroma channels (B - Y, R - Y; mean of the two) + tanh_tv of the luma Y of R (weights 1 : 1, one w4 for both)
                                 # | "split_lor": as "split" but the luma part is the Lorentzian c * log(1 + (|d| / c)^2) (force ~0 for tiny d, 1 at d = c, falls above)
    rec_loss: str = "l1"         # [diagnostic switch; default = the agreed design] form of L1 and L2: "l1" | "charbonnier"
    charb_eps: float = 1e-3      # [interim] Charbonnier epsilon: sqrt(e^2 + eps^2) - eps (zero at e = 0, smooth there)
    rec_tol: Optional[float] = None    # [D1 = 4.0 chosen after the no-training test; None = base L1] L1 only counts error beyond rec_tol * sigma_hat:
                                       # mean(max(|R*L - I| - rec_tol * sigma_hat, 0)); sigma_hat has the intensity scale of I
    out_color_balance: str = "none"    # [output step, default off] "none" | "gray_world" | "gray_world_luma": enhance() scales each colour channel so the three
    out_exposure: str = "none"   # [output step, default off = the agreed design] "hold": per image, scale R so its mean BT.601 luma equals that of R_start (the formula's exposure), then clamp to [0,1]. Reference-free, no parameter
                                       # channel means are equal (gray_world); gray_world_luma then rescales every pixel back to its own luma, so only the colour
                                       # changes. Uses the output image only, no reference. Not used in training.
    out_detail: str = "none"           # [output step, default off] "none" | "cored" | "cored_luma": enhance() adds the fine detail of R_start (R_start - gaussian(R_start, detail_sigma))
                                       # to R, after removing everything below detail_k * sigma_hat * F / L0 (soft threshold). "cored_luma" takes the detail of the luma of
                                       # R_start only and adds it equally to the three channels (no colour detail). Image only, no reference. Not used in training.
    detail_k: float = 4.0              # [fixed by reasoning, not tuned: same band as sigma_r = 4 * sigma_hat] noise threshold of out_detail, in units of sigma_hat
    detail_sigma: float = 2.0          # [fixed before looking] Gaussian scale (pixels) that separates fine detail from the smooth part
    out_bound: Optional[float] = None  # [diagnostic switch; None = unbounded, as agreed] corrections d = b * tanh(d_raw / b)
    w4: Optional[float] = None   # [8b] None = calculated once from the start-state gradients, then fixed
    edge_keep: bool = False      # [switch, default off = the agreed design] Loss 5: keep the strong luma edges of R_start (mask M: gradient > tau = r_smooth_c * sigma_hat * F / L0)
    w5: Optional[float] = None   # [rule fixed in advance] None = calculated once (balance.set_w5): at R_start blurred with a Gaussian of sigma 1, w5 * |grad L5| = w4 * |grad L4|
    bright_keep: bool = False    # [switch, default off = the agreed design] Loss 6: keep the per-image mean luma of R equal to that of R_start (the formula's exposure); stops the network's brightness drift
    w6: Optional[float] = None   # [rule fixed in advance] None = calculated once (balance.set_w6): w6 * |grad L6| = w4 * |grad L4| at the start state shifted up by +0.05 (5% of full range)
    smooth_gate: str = "none"    # [switch, default off = the agreed design] "hmm": luma smoothing weight 1 - P(structure) of the HMRF (hmm.py). "coherence": the luma part of Loss 4 (split) is weighted by 1 - coherence of the structure tensor of R_start (smooth less along coherent structure)
    edge_mask: str = "threshold" # [switch, default = the old rule] mask M of Loss 5: "threshold" (g(Y_start) > tau) | "hmm" (P(structure) > 0.5 from hmm.py)
    hmm_beta: float = 1.0        # [fixed by reasoning, not tuned] Potts strength of the HMRF (neighbours tend to share the state)
    hmm_iters: int = 8           # [fixed] mean-field sweeps per EM round
    hmm_em_iters: int = 3        # [fixed] EM rounds per image
    hmm_ratio_min: float = 4.0   # [fixed by reasoning: same noise band as sigma_r = 4 sigma_hat] smallest mean of the structure state, in units of the noise energy
    gate_sigma: float = 2.0      # [fixed by reasoning: the same sigma as detail_sigma] Gaussian window of the structure tensor, in pixels
    consist: bool = False        # [switch, default off = the agreed design] Loss 7: R of the input plus synthetic noise must equal R of the input (the first is trained, the second is the detached target)
    w7: Optional[float] = None   # [rule fixed in advance] None = calculated once (balance.set_w7): w7 * |grad L7| = w4 * |grad L4| at the start state of the noisy input
    consist_noise: str = "signal"  # [fixed by reasoning] "signal": variance sigma_hat^2 * I_c / mean(I) (grows with the pixel value, Poisson-like); "gauss": variance sigma_hat^2. Level = sigma_hat of the image itself (not tuned)
    balance_ratio: float = 1.0   # [interim] w4 is set so that w4*|grad L4| = ratio * w3*|grad L3| at the start state
    balance_images: int = 32     # [interim] number of training images used for that calculation

    def to_dict(self):
        return asdict(self)
