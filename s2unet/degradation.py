"""
Auxiliary image generation and the self-supervised denoising mechanism.

Paper: Sec. III-C (Eq. 8), Sec. III-F (Eq. 9, Eq. 10) and Algorithm 1
lines 1-2.
"""

import torch


def gamma_correct(image: torch.Tensor, gamma: float) -> torch.Tensor:
    """Auxiliary image of Eq. (8):  I_n = I_l ** gamma.

    Algorithm 1, line 1:  I_n = I_l^gamma.
    Sec. III-C and Sec. IV-B5 fix gamma = 0.8, so I_n is brighter than I_l and
    the two images share the same reflectance up to R^(gamma-1) ~ 1.

    Args:
        image: (B, 3, H, W), values in [0, 1].
        gamma: correction factor.
    """
    return torch.clamp(image, min=0.0) ** gamma


def poisson_sample(image: torch.Tensor, scale: float,
                   clamp: bool = False) -> torch.Tensor:
    """Noisy observation of Eq. (9):  I_n = P(s * I) / s.

    Algorithm 1, line 2:  I_l,n = P(s*I_l)/s ,  I_n,n = P(s*I_n)/s.

    Paper, Sec. III-C, verbatim:
        "for each pixel of the input, we extract its value and scale it to the
         range of [0, s] using a scale factor of s.  This scaled value is fed
         into a Poisson distribution to obtain a sampled Poisson random value,
         which is then re-scaled back to the original range (i.e., [0, 1])."

    This is a replacement of the pixel value by a Poisson draw, not an addition
    of a noise image on top of the clean one.  Eq. (9) and Algorithm 1 both
    write the operation as a plain division, and Eq. (10) then re-reads the
    result as "signal plus noise":  I_l,n = (R + N_l) * L_l.

    Args:
        image: (B, 3, H, W), values in [0, 1].
        scale: s of Eq. (9); the paper uses s = 1000 (Sec. IV-A1, IV-B2).
        clamp: clamp the result back into [0, 1].  Not in the paper; off by
               default so the operation matches Eq. (9) literally.
    """
    noisy = torch.poisson(torch.clamp(image, min=0.0) * scale) / scale
    if clamp:
        noisy = torch.clamp(noisy, 0.0, 1.0)
    return noisy


def build_training_inputs(low_light: torch.Tensor, gamma: float,
                          scale: float, clamp: bool = False,
                          use_gamma: bool = True):
    """Algorithm 1, lines 1-2.

    Returns:
        i_l   : clean low-light image              I_l
        i_n   : clean gamma-corrected auxiliary    I_n
        i_l_n : Poisson-sampled low-light image    I_l,n   (ID module input)
        i_n_n : Poisson-sampled auxiliary image    I_n,n   (ID module input)

    With use_gamma=False, I_n is I_l, so i_l_n and i_n_n are two independent
    Poisson draws of the SAME image.  See config.DegradationConfig.

    The clean I_l and I_n are kept because they are the observations used by
    the gradient-descent steps inside the unfolding module (Eq. 7, and the two
    black arrows that enter every stage from the top and bottom of Fig. 2) and
    the targets of the reconstruction losses L_ir and L_rec (Eq. 12, Eq. 14).
    """
    i_l = low_light
    # use_gamma=False is the null control: the auxiliary branch becomes the
    # input itself, so the two branches differ only by their Poisson draw.
    i_n = gamma_correct(i_l, gamma) if use_gamma else i_l
    i_l_n = poisson_sample(i_l, scale, clamp)
    i_n_n = poisson_sample(i_n, scale, clamp)
    return i_l, i_n, i_l_n, i_n_n
