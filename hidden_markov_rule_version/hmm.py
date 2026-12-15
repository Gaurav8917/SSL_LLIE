"""Rule version of a Hidden Markov Random Field for noise-vs-structure (reference-free, nothing learned by gradient descent).

Observation per pixel: r = (gx^2 + gy^2) / s^2 of the luma Y of R_start, g = central difference / 2, s = amplified noise = sigma_hat * F / L0.
  (If the luma noise has standard deviation s, each of gx, gy has variance s^2 / 2, so gx^2 + gy^2 is exponential with mean s^2, hence r ~ Exp(1) in a noise pixel.)
Hidden state per pixel:  0 = flat / noise,  1 = structure.
  state 0:  r ~ Exp(mean 1)                       (fixed by the noise model above)
  state 1:  r ~ Exp(mean mu), mu >= ratio_min     (mu estimated per image by EM; ratio_min = 4 is the same noise band as sigma_r = 4 sigma_hat)
Markov prior: Potts on the 4-neighbour grid, strength beta; solved by mean field (q = P(state 1)).
Per image: em_iters rounds of [mean-field sweeps -> update pi = mean q and mu = sum(q r) / sum(q)].
Constants (beta, iters, ratio_min) are fixed by reasoning, not tuned. The result is detached: it is a weight / mask, not a trained quantity.
"""
import torch
import torch.nn.functional as Fn


def _central_grad_energy(Y: torch.Tensor) -> torch.Tensor:
    P = Fn.pad(Y, (1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (P[..., 1:-1, 2:] - P[..., 1:-1, :-2])
    gy = 0.5 * (P[..., 2:, 1:-1] - P[..., :-2, 1:-1])
    return gx * gx + gy * gy


def _neighbour_sum(t: torch.Tensor) -> torch.Tensor:
    P = Fn.pad(t, (1, 1, 1, 1), mode="replicate")
    return P[..., :-2, 1:-1] + P[..., 2:, 1:-1] + P[..., 1:-1, :-2] + P[..., 1:-1, 2:]


@torch.no_grad()
def hmm_structure_posterior(Y: torch.Tensor, noise: torch.Tensor, beta: float = 1.0, iters: int = 8,
                            em_iters: int = 3, ratio_min: float = 4.0, pi_init: float = 0.2):
    """Y (B,1,H,W) luma map; noise (B,1,H,W) amplified noise std s (> 0).
    Returns q (B,1,H,W) = P(structure | whole image) in [0,1], and a dict with the per-image pi (B,) and mu (B,)."""
    if beta < 0 or iters < 1 or em_iters < 1 or ratio_min <= 1.0:
        raise ValueError("need beta >= 0, iters >= 1, em_iters >= 1, ratio_min > 1")
    r = _central_grad_energy(Y.detach()) / noise.detach().clamp_min(1e-6) ** 2
    b = Y.shape[0]
    pi = torch.full((b, 1, 1, 1), pi_init, device=Y.device, dtype=Y.dtype)
    mu = torch.full((b, 1, 1, 1), 2.0 * ratio_min, device=Y.device, dtype=Y.dtype)
    q = torch.zeros_like(r)
    for _ in range(em_iters):
        llr = torch.log(pi / (1.0 - pi)) - torch.log(mu) + r * (1.0 - 1.0 / mu)       # log p(r|1) - log p(r|0) + log prior odds
        q = torch.sigmoid(llr)
        for _ in range(iters):                                                           # mean field of the Potts prior
            q = torch.sigmoid(llr + beta * _neighbour_sum(2.0 * q - 1.0))
        pi = q.mean(dim=(1, 2, 3), keepdim=True).clamp(0.01, 0.99)
        mu = ((q * r).sum(dim=(1, 2, 3), keepdim=True) / q.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)).clamp(ratio_min, 1e4)
    return q, {"pi": pi.view(-1), "mu": mu.view(-1)}
