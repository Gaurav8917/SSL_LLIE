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
        t_l, t_n = i_l, i_n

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
        t_l, t_n = i_l, i_n
        r_stages = out["r_stages"]
        l_l_stages = out["l_l_stages"]
        l_n_stages = out["l_n_stages"]
        num_stages = len(r_stages)

        # Target of the maximum-entropy term, Eq. (15).  Constant.
        he_target = histogram_equalize(max_rgb(i_l), self.he_bins)

        zero = torch.zeros((), device=i_l.device, dtype=i_l.dtype)
        l_rec = zero.clone()
        l_rm = zero.clone()     # maximum-entropy part of L_R
        l_rg = zero.clone()     # gradient-regularisation part of L_R
        l_s = zero.clone()

        for k in range(num_stages):
            r_k = r_stages[k]
            l_l_k = l_l_stages[k]
            l_n_k = l_n_stages[k]

            # omega_k: 0.3 for k < T, 1.0 for k = T (Sec. III-G2).
            omega = (self.omega_final if k == num_stages - 1
                     else self.omega_intermediate)

            # L_rec, Eq. (14).
            l_rec = l_rec + l1(t_l - r_k * l_l_k) + l1(t_n - r_k * l_n_k)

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

        return {"L_rec": l_rec, "L_Rm": l_rm, "L_Rg": l_rg, "L_R": l_r,
                "L_s": l_s, "L_il": l_il, "L_uf": l_uf}

    # ------------------------------------------------------------- forward --
    def forward(self, out: Dict) -> Dict[str, torch.Tensor]:
        id_terms = self.id_loss(out)
        uf_terms = self.uf_loss(out)
        total = id_terms["L_id"] + uf_terms["L_uf"]
        terms = {**id_terms, **uf_terms}

        terms["L_total"] = total
        return terms
