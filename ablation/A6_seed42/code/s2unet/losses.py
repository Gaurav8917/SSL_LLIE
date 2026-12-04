"""
Loss functions.

Paper: Sec. III-G, Eq. (11) - Eq. (17).  Weights from Sec. IV-A1.

    L_total = L_id + L_uf                                          (Eq. 11)

    L_id  = L_ir + L_con + L_iie                                   (Eq. 12)
    L_uf  = L_rec + L_R + L_s + mu * L_il                          (Eq. 13)

Every ||.||_1 below is implemented as the mean absolute value over all
elements of the tensor, which is the usual convention for an L1 image loss and
keeps all terms on a comparable scale (see EXPLANATION.txt section 6.4).
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .noise_estimator import gaussian_nll, inverse_variance_weights


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def l1(x: torch.Tensor) -> torch.Tensor:
    """||x||_1, as a mean over all elements."""
    return torch.mean(torch.abs(x))


def max_rgb(image: torch.Tensor) -> torch.Tensor:
    """max_{c in {R,G,B}} I^(c) - the per-pixel maximum channel map.

    Used as the initial illumination estimate of LIME (paper reference [31]);
    it is the target of L_iie (Eq. 12) and L_il (Eq. 17), and the input of the
    histogram equalisation in L_R (Eq. 15).
    """
    return torch.amax(image, dim=1, keepdim=True)


def spatial_gradients(x: torch.Tensor):
    """Horizontal and vertical gradients, both kept at the input resolution.

    Paper, Sec. III-G2: "nabla represents the gradient computation in the
    horizontal and vertical directions".  Forward differences with replicate
    padding so the last row/column has a defined value.
    """
    grad_x = x[:, :, :, 1:] - x[:, :, :, :-1]
    grad_y = x[:, :, 1:, :] - x[:, :, :-1, :]
    # Zero-pad (not replicate): replicate would count the last column/row twice.
    grad_x = F.pad(grad_x, (0, 1, 0, 0))
    grad_y = F.pad(grad_y, (0, 0, 0, 1))
    return grad_x, grad_y


def tone_target(v: torch.Tensor, mode: str, mean_goal: float = 0.4) -> torch.Tensor:
    """A3: per-image brightness target for L_R in place of H(.) (ablation).

    v: (B,1,H,W) max-RGB of the input in [0,1].
      adagamma_v : v ** g, g = clip(0.5 + 0.4 d, 0.5, 0.9), d = mean/median of v (same formula as A1)
      meangamma  : v ** g with g chosen so that mean(v ** g) = mean_goal (g clipped to [0.25, 1])
    """
    v = torch.clamp(v, 1e-6, 1.0)
    flat = v.flatten(1)
    if mode == "adagamma_v":
        d = 0.5 * (flat.mean(1) + flat.median(1).values)
        g = torch.clamp(0.5 + 0.4 * d, 0.5, 0.9)
    elif mode == "meangamma":
        m = torch.clamp(flat.mean(1), 1e-4, 0.999)
        g = torch.clamp(torch.log(torch.full_like(m, mean_goal)) / torch.log(m), 0.25, 1.0)
    else:
        raise ValueError(f"unknown target mode {mode}")
    return v ** g.view(-1, 1, 1, 1)


def histogram_equalize(x: torch.Tensor, bins: int = 256) -> torch.Tensor:
    """H(.) of Eq. (15): standard per-image histogram equalisation.

    Implements the classic 8-bit formula, identical to cv2.equalizeHist:

        out = (cdf(v) - cdf_min) / (N - cdf_min)

    The input of H(.) is always a constant (a function of the observed image),
    so this runs under no_grad and carries no gradient.

    Args:
        x: (B, 1, H, W) in [0, 1].
    Returns:
        (B, 1, H, W) in [0, 1].
    """
    with torch.no_grad():
        b, c, h, w = x.shape
        flat = torch.clamp(x, 0.0, 1.0).reshape(b, -1)
        idx = torch.round(flat * (bins - 1)).long()

        hist = torch.zeros(b, bins, device=x.device, dtype=x.dtype)
        hist.scatter_add_(1, idx, torch.ones_like(flat))

        cdf = torch.cumsum(hist, dim=1)

        # cdf_min = smallest non-zero cdf value of each image.
        masked = torch.where(cdf > 0, cdf, torch.full_like(cdf, float("inf")))
        cdf_min = torch.amin(masked, dim=1, keepdim=True)

        total = cdf[:, -1:].clone()
        denom = torch.clamp(total - cdf_min, min=1.0)
        lut = torch.clamp((cdf - cdf_min) / denom, 0.0, 1.0)

        out = torch.gather(lut, 1, idx)
    return out.reshape(b, c, h, w)


# --------------------------------------------------------------------------- #
# GAP-L3: asymmetric exposure loss
# --------------------------------------------------------------------------- #
def asymmetric_exposure(enhanced: torch.Tensor, target: float, tau: float,
                        patch: int = 16) -> torch.Tensor:
    """Asymmetric quantile (pinball) exposure loss. GAP-L3.

        L = mean( tau * max(E - y, 0) + (1 - tau) * max(y - E, 0) )

    with y the local patch-mean brightness and E the target. tau > 0.5 penalises
    under-exposure more than over-exposure (or vice versa) — an asymmetry no
    existing sRGB self-supervised LLIE loss has (Zero-DCE L_exp, S2UNet's
    histogram target, InterLight compound loss are all symmetric). tau = 0.5
    recovers the symmetric L1 exposure loss.
    """
    lum = enhanced.mean(dim=1, keepdim=True)
    y = torch.nn.functional.avg_pool2d(lum, patch, patch, 0)
    e = torch.as_tensor(target, device=enhanced.device, dtype=enhanced.dtype)
    under = torch.clamp(e - y, min=0.0)
    over = torch.clamp(y - e, min=0.0)
    return (tau * under + (1.0 - tau) * over).mean()


# --------------------------------------------------------------------------- #
# Loss module
# --------------------------------------------------------------------------- #
class S2UNetLoss(nn.Module):
    """L_total of Eq. (11)."""

    def __init__(self, cfg=None):
        super().__init__()
        if cfg is None:
            from config import get_config
            cfg = get_config()
        c = cfg.loss
        self.lambda1 = c.lambda1
        self.lambda2 = c.lambda2
        self.lambda3 = c.lambda3
        self.theta = c.theta
        self.mu = c.mu
        self.omega_intermediate = c.omega_intermediate
        self.omega_final = c.omega_final
        self.he_bins = c.he_bins
        self.target_mode = getattr(c, "target_mode", "he")   # A3 (ablation); "he" = paper
        self.target_mean = getattr(c, "target_mean", 0.4)

        # GAP-L3: asymmetric exposure loss (additive; original S2UNet has none).
        self.use_exposure = getattr(c, "use_asym_exposure", False)
        self.exp_target = getattr(c, "exp_target", 0.6)
        self.exp_tau = getattr(c, "exp_tau", 0.7)
        self.exp_patch = getattr(c, "exp_patch", 16)
        self.exp_weight = getattr(c, "exp_weight", 1.0)
        # GAP-A2 noise-weighted cross-view term weight.
        self.noise_weight = getattr(cfg.degradation, "noise_weight", 0.5)
        # GAP-M1 Neighbor2Neighbor regulariser weight (only active when the
        # model emits "p_ref_in"/"p_ref_tgt", i.e. in three-view mode).
        self.n2n_reg_weight = float(getattr(cfg.degradation, "n2n_reg_weight", 1.0))
        # Colour-preservation weight (baseline, not novelty).
        self.colour_weight = getattr(c, "colour_weight", 0.0)
        # Detach the structure-aware weights of L_s (theta of Eq. 16).  Without
        # it the network can lower the penalty by sharpening R.
        self.detach_smooth_weight = bool(getattr(c, "detach_smooth_weight", True))

    # ------------------------------------------------------- ID module loss --
    def id_loss(self, out: Dict) -> Dict[str, torch.Tensor]:
        """L_id = L_ir + L_con + L_iie, Eq. (12).

        Note the reconstruction target: the CLEAN images I_l and I_n, while the
        ID module only ever saw the Poisson-sampled I_l,n and I_n,n.  This is
        the Noise2Noise-style self-supervised denoising mechanism of Sec. III-F:
        "the obtained reflectance and illumination should reconstruct the
         original images, i.e. R_l,0 * L_l,0 ~ I_l and R_n,0 * L_n,0 ~ I_n".
        """
        i_l, i_n = out["i_l"], out["i_n"]
        r_l0, r_n0 = out["r_l0"], out["r_n0"]
        l_l0, l_n0 = out["l_l0"], out["l_n0"]
        # Reconstruction targets.  Baseline: the observations themselves.
        # Three-view mode: the independent target view (never an input).
        t_l = out.get("tgt_l", i_l)
        t_n = out.get("tgt_n", i_n)

        # L_ir: initial reconstruction loss.
        l_ir = l1(t_l - r_l0 * l_l0) + l1(t_n - r_n0 * l_n0)

        # L_con: reflectance consistency between the two illuminations.
        l_con = l1(r_l0 - r_n0)

        # L_iie: initial illumination estimation loss.
        l_iie = l1(l_l0 - max_rgb(i_l)) + l1(l_n0 - max_rgb(i_n))

        return {"L_ir": l_ir, "L_con": l_con, "L_iie": l_iie,
                "L_id": l_ir + l_con + l_iie}

    # ------------------------------------------------------- UF module loss --
    def uf_loss(self, out: Dict) -> Dict[str, torch.Tensor]:
        """L_uf = L_rec + L_R + L_s + mu * L_il, Eq. (13)."""
        i_l, i_n = out["i_l"], out["i_n"]
        t_l = out.get("tgt_l", i_l)
        t_n = out.get("tgt_n", i_n)
        r_stages = out["r_stages"]
        l_l_stages = out["l_l_stages"]
        l_n_stages = out["l_n_stages"]
        num_stages = len(r_stages)

        # GAP-A2 log-variance maps (None when the estimator is off).
        logvar_l, logvar_n = out.get("logvar_l"), out.get("logvar_n")
        use_nw = logvar_l is not None

        # Target of the maximum-entropy term, Eq. (15).  Constant.  In
        # three-view mode it is built from the mean of the two input views,
        # which is less noisy than a single view.
        he_src = out.get("ref", i_l)
        if self.target_mode == "he":
            he_target = histogram_equalize(max_rgb(he_src), self.he_bins)
        else:
            he_target = tone_target(max_rgb(he_src), self.target_mode, self.target_mean)

        zero = torch.zeros((), device=i_l.device, dtype=i_l.dtype)
        l_rec = zero.clone()
        l_rm = zero.clone()     # maximum-entropy part of L_R
        l_rg = zero.clone()     # gradient-regularisation part of L_R
        l_s = zero.clone()
        l_nw = zero.clone()     # GAP-A2: inverse-variance weighted cross-view L1
        l_nll = zero.clone()    # GAP-A2: NLL that trains the estimator only

        for k in range(num_stages):
            r_k = r_stages[k]
            l_l_k = l_l_stages[k]
            l_n_k = l_n_stages[k]

            # omega_k: 0.3 for k < T, 1.0 for k = T (Sec. III-G2).
            omega = (self.omega_final if k == num_stages - 1
                     else self.omega_intermediate)

            # L_rec, Eq. (14).  Baseline: against the observations.  Three-view
            # mode: against the independent target view (cross-view prediction).
            l_rec = l_rec + l1(t_l - r_k * l_l_k) + l1(t_n - r_k * l_n_k)

            # GAP-A2.  The residual is floored by the target's noise, so the
            # Gaussian NLL has a finite minimum at the true noise variance.
            #   - the main network sees inverse-variance weights (detached):
            #     noisy pixels count less, the loss scale is unchanged;
            #   - the estimator is trained by the NLL on the detached residual.
            if use_nw:
                for l_k, t, lv in ((l_l_k, t_l, logvar_l), (l_n_k, t_n, logvar_n)):
                    res = r_k * l_k - t
                    l_nw = l_nw + torch.mean(inverse_variance_weights(lv)
                                             * torch.abs(res))
                    l_nll = l_nll + gaussian_nll(res.detach(), lv)

            # L_R, Eq. (15).
            grad_r_x, grad_r_y = spatial_gradients(r_k)
            abs_grad_r_x, abs_grad_r_y = torch.abs(grad_r_x), torch.abs(grad_r_y)

            entropy_term = l1(max_rgb(r_k) - he_target)
            gradient_term = torch.mean(abs_grad_r_x + abs_grad_r_y)
            l_rm = l_rm + omega * self.lambda1 * entropy_term
            l_rg = l_rg + omega * self.lambda2 * gradient_term

            # L_s, Eq. (16).  No omega weighting in the paper.
            gx_w = abs_grad_r_x.detach() if self.detach_smooth_weight else abs_grad_r_x
            gy_w = abs_grad_r_y.detach() if self.detach_smooth_weight else abs_grad_r_y
            w_x = torch.exp(-self.theta * gx_w)
            w_y = torch.exp(-self.theta * gy_w)
            for l_k in (l_l_k, l_n_k):
                g_x, g_y = spatial_gradients(l_k)
                l_s = l_s + self.lambda3 * torch.mean(
                    torch.abs(g_x) * w_x + torch.abs(g_y) * w_y
                )

        # L_il, Eq. (17): final stage only.
        l_il = (l1(l_l_stages[-1] - max_rgb(i_l))
                + l1(l_n_stages[-1] - max_rgb(i_n)))

        l_r = l_rm + l_rg
        l_uf = l_rec + l_r + l_s + self.mu * l_il

        if use_nw:
            l_uf = l_uf + self.noise_weight * l_nw + l_nll

        # GAP-M1: Neighbor2Neighbor regulariser on the final reconstruction.
        l_n2n = zero.clone()
        if self.n2n_reg_weight > 0 and "p_ref_in" in out:
            p = r_stages[-1] * l_l_stages[-1]
            l_n2n = l1((p - t_l) - (out["p_ref_in"] - out["p_ref_tgt"]))
            l_uf = l_uf + self.n2n_reg_weight * l_n2n

        return {"L_rec": l_rec, "L_Rm": l_rm, "L_Rg": l_rg, "L_R": l_r,
                "L_s": l_s, "L_il": l_il, "L_nw": l_nw, "L_nll": l_nll,
                "L_n2n": l_n2n, "L_uf": l_uf}

    # ------------------------------------------------------------- forward --
    def forward(self, out: Dict) -> Dict[str, torch.Tensor]:
        id_terms = self.id_loss(out)
        uf_terms = self.uf_loss(out)
        total = id_terms["L_id"] + uf_terms["L_uf"]
        terms = {**id_terms, **uf_terms}

        # GAP-L3: asymmetric exposure on the final enhanced reflectance.
        if self.use_exposure:
            l_exp = asymmetric_exposure(
                out["enhanced"], self.exp_target, self.exp_tau, self.exp_patch)
            total = total + self.exp_weight * l_exp
            terms["L_exp"] = l_exp

        # Colour preservation (baseline Retinex machinery, NOT part of the
        # M1/L3/A2 novelty). The enhanced reflectance must keep the input's
        # chromaticity: normalising both to unit channel-sum and matching the
        # colour ratios anchors hue/saturation and prevents the grayscale
        # collapse that the max-entropy term (which only sees max_c R) causes.
        if self.colour_weight > 0:
            enh = out["enhanced"]
            inp = out.get("ref", out["i_l"])
            eps = 1e-4
            enh_chroma = enh / (enh.sum(dim=1, keepdim=True) + eps)
            inp_chroma = inp / (inp.sum(dim=1, keepdim=True) + eps)
            # Chromaticity of very dark pixels is dominated by noise: weight
            # each pixel by its (detached) brightness, normalised to mean 1.
            wgt = inp.detach().mean(dim=1, keepdim=True)
            wgt = wgt / wgt.mean().clamp_min(1e-6)
            l_colour = torch.mean(wgt * torch.abs(enh_chroma - inp_chroma))
            total = total + self.colour_weight * l_colour
            terms["L_colour"] = l_colour

        terms["L_total"] = total
        return terms
