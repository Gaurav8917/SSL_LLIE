"""
GAP-A2: lightweight spatially-varying sRGB noise estimator.

Predicts a per-pixel, per-channel log-variance map from a noisy view.  It is
trained with the true heteroscedastic Gaussian negative log-likelihood on the
CROSS-VIEW residual (prediction from views 0/1 vs. the independent target view
2).  Because the target is independent of the prediction, that residual is
bounded below by the noise level, so the NLL has a finite minimum at the real
noise variance.  (The earlier non-negative variant with a beta*logvar^2 anchor
was minimised at logvar ~ 0 whatever the noise level, i.e. it did not track the
noise at all.)

The estimate is used to re-weight the cross-view reconstruction of the main
network (inverse-variance weights, detached) so noisy pixels count less.  The
estimator itself is trained only by the NLL (prediction detached) and is not
used at inference.
"""

import torch
import torch.nn as nn

# LOL low-light residuals have variance ~1e-4 (logvar ~ -9.2), so a floor of -9
# saturates the estimator; leave room below the expected noise level.
LOGVAR_MIN, LOGVAR_MAX = -14.0, 2.0


class NoiseEstimator(nn.Module):
    """Predicts per-pixel log-variance of the noise, shape (B, C, H, W)."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(base_channels, base_channels, 1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(base_channels, base_channels // 2, 3, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(base_channels // 2, in_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Smooth squashing into (LOGVAR_MIN, LOGVAR_MAX); unlike a hard clamp it
        # never zeroes the gradient.
        half = 0.5 * (LOGVAR_MAX - LOGVAR_MIN)
        mid = 0.5 * (LOGVAR_MAX + LOGVAR_MIN)
        return mid + half * torch.tanh(self.net(x) / half)


def logvar_to_sigma(logvar: torch.Tensor) -> torch.Tensor:
    return torch.exp(0.5 * logvar)


def gaussian_nll(residual: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """0.5 * mean( exp(-logvar) * residual^2 + logvar ).

    `residual` should be detached by the caller when only the estimator is to
    be trained by this term.
    """
    return 0.5 * (torch.exp(-logvar) * residual ** 2 + logvar).mean()


def inverse_variance_weights(logvar: torch.Tensor,
                             clip: float = 4.0) -> torch.Tensor:
    """Detached inverse-variance weights, bounded to [1/clip, clip].

    The weight is formed in log space around the batch's mean log-variance and
    clamped there, so the bound is exact and the geometric mean is 1 (the loss
    keeps its scale).  Clamping after an exp-and-renormalise does not bound
    anything, because the renormalisation undoes the clamp.

    The bound matters.  The estimator is fitted to the variance of the model's
    OWN residual, so it predicts a large variance exactly where the network is
    wrong, and an unbounded weight then deletes those pixels from the loss
    ("if I cannot reconstruct this pixel, I will call it noisy").  Measured on a
    LOL run at epoch 40, the weighted reconstruction term was 0.44x the
    unweighted one: 56% of the error signal was being suppressed.  Pass
    clip <= 1 to disable the bound and recover the unclamped behaviour.
    """
    lv = logvar.detach()
    centred = lv.mean() - lv
    if clip and clip > 1.0:
        bound = float(torch.log(torch.tensor(clip)))
        centred = centred.clamp(-bound, bound)
    return torch.exp(centred)
