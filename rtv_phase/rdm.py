"""RDM (NSR-NET, Gao et al. 2026) with ZS-N2N pair losses, applied to the REFLECTANCE."""
import torch                                                   # tensors
import torch.nn as nn                                          # layers
import torch.nn.functional as Fn                               # mean squared error

from rdm_phase.rdm import diagonal_pair, smoothness            # tested helpers: pair split and smoothness


class ReflectanceRDM(nn.Module):   # network
    """Predicts the noise f(R). Output = R - f(R), limited to delta..r_max (not to 1)."""

    def __init__(self, r_max=4.0, delta=1e-6):   # helper
        super().__init__()                                     # set up the module
        self.r_max, self.delta = r_max, delta                  # output limits
        act = nn.LeakyReLU(0.2)                                # activation
        self.f = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), act,      # layer 1: 3 -> 64
                               nn.Conv2d(64, 64, 3, padding=1), act,     # layer 2: 64 -> 64
                               nn.Conv2d(64, 32, 3, padding=1), act,     # layer 3: 64 -> 32
                               nn.Conv2d(32, 3, 1))                      # layer 4: noise in R, G, B

    def forward(self, R):   # helper
        return (R - self.f(R)).clamp(self.delta, self.r_max)   # remove the predicted noise


def noise_loss(model, R, w_pair=400.0, w_smooth=10.0):   # helper
    """Self-supervised denoising loss on a reflectance batch. No clean target is used."""
    r1, r2 = diagonal_pair(R)                                              # two half-size copies
    p1, p2 = r1 - model.f(r1), r2 - model.f(r2)                            # denoise each copy
    res = Fn.mse_loss(p1, r2) + Fn.mse_loss(p2, r1)                        # each copy is the other's target
    clean = model(R)                                                       # denoise the full image
    c1, c2 = diagonal_pair(clean)                                          # split the full-size answer
    cons = Fn.mse_loss(p1, c1) + Fn.mse_loss(p2, c2)                       # both answers must agree
    sm = smoothness(clean)                                                 # neighbour differences
    return w_pair * (res + cons) + w_smooth * sm, res, cons, sm            # total and parts
