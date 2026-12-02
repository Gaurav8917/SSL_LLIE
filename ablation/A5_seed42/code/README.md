# ablation: paper code + one change at a time

Same code as `basepaper/` plus switches. With no flags it reproduces `basepaper/`
exactly (checked: same parameters, same loss, same output for the same seed).
Evaluate every row identically: 256x256, RGB PSNR/SSIM, `last.pth`, same seed.

| Step | Flags | Change |
|---|---|---|
| A0 | (none) | Paper: I_n = I_l^0.8, Poisson noise |
| L3 | `--exposure 1.0` | Asymmetric exposure loss on the output (target 0.6, tau 0.7) |
| M1 | `--checkerboard` | Three-view pixel sampling (2 input views + held-out target) replaces Poisson noise and the gamma image |
| M1b | `--checkerboard --gamma_views` | M1 plus the paper's gamma pair: branch n sees v1^0.8 and is trained against v2^0.8. Restores the brightness anchor that plain M1 drops (plain M1 peaks at epoch 3, then decays) |
| M1b+A2 | `--checkerboard --gamma_views --noise_est` | M1b plus the noise estimator |
| M1+A2 | `--checkerboard --noise_est` | Adds per-pixel noise estimator and inverse-variance weights |
| A1 | `--aux adagamma` / `adagamma_v` | Per-image gamma instead of 0.8 (not combinable with `--checkerboard`) |

Baseline to beat (seed 42): 19.466 dB / 0.8099 SSIM (RGB, epoch 120).
The GAP code comes from branch `archive-gap-novelty`.

## Viewing one image during training (not saved)
`--show_image 493.png --show_every 10` displays input | enhanced | reference using the
current `best.pth` every 10 epochs. It only renders when train.py runs inside the notebook
kernel (see the runpy cell in the Kaggle instructions), not through `!python`.

## Keeping results
Every run folder (`ablation/<run>/`) holds `best.pth`, `last.pth`, `config.json`, `train_log.txt`,
a README with the numbers, and `code/`, the exact code snapshot used (repo commit noted in its README).


## A3: per-image brightness target for L_R

`--target he` (paper, default), `--target meangamma` (V ** g, g chosen so the mean brightness is about 0.4), `--target adagamma_v` (the A1 gamma formula applied to the target only).
The network input and the auxiliary image are unchanged; only the target of the maximum-entropy term in Eq. (15) changes.


## A4 / A5: R-Prox and L-Prox changes

- `--gain_cond` (A4): R-Prox gets the noise-gain map `0.05 / (L + 0.05)` as an extra input (zero-initialised).
- `--curve_iters N` (A5): R-Prox also predicts per-pixel, per-channel curve parameters alpha in (-1, 1); the curve `x + alpha x (1 - x)` is applied N times and only its change is added to the R-Prox output.
- `--global_lprox` (A5): the first residual block of each L-Prox gets a gate computed from the mean of its hidden features over the whole image.

All new layers are zero-initialised, so each variant starts exactly as the paper's network (checked: same output, same parameter count with flags off; +891 / +6,336 / +7,227 parameters for curve 3 / global / both).
