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


## A6: Multinex prior maps as extra inputs (`--priors`)

Analytic maps from Multinex (Brateanu et al., CVPR 2026, arXiv 2604.10359), written from the paper's formulas
(the authors' code was not read). They are plain functions of the RGB input, so no labels are needed.
`s2unet/priors.py`:

- luminance stack, 4 maps (Rec.709 luma, max-RGB, HSL lightness, sqrt(R^2+G^2+B^2)) added to the first residual block of L_l-Prox and L_n-Prox (each from its own observation);
- colour stack, 5 maps (Cb, Cr, chromaticity r and g, saturation) added to R-Prox after conv1 (from I_l).

Each stack goes through one 1x1 conv, zero-initialised, so the network starts exactly as the paper's one.
Checked: flag off gives the same output and 148,684 parameters as before; flag on adds 1,536 parameters (150,220), gives the same output at initialisation,
and the gradient reaches the new layers after the first optimiser step (at step 0 it is zero because the layer after each new conv is zero-initialised too).
During training the maps are computed from the noisy ID-module inputs; at test time from the image itself.
Use `--priors` in `inference.py` for a checkpoint trained with it. Multinex itself is supervised; whether the maps help without labels is what this run tests.


## A7: analytic initial illumination (`--analytic_L`)

The ID module normally predicts L0 with a learned head. With `--analytic_L` that head is not built and
L0 is computed from the ID-module input (no learned weights, `s2unet/analytic_illum.py`):

- `--analytic_L maxrgb`: L0 = max(R, G, B).
- `--analytic_L envelope --wavelet_level J` (default 3): L0 = max(db6 low-pass level J of max-RGB, max-RGB).

L0 is clamped to >= 0.05 (`analytic_L_floor`, my choice). R0 still comes from the ID module; the unfolding stages and L-Prox are unchanged,
so L-Prox can only correct L0.
Why the envelope: a plain low-pass of max-RGB is below max-RGB in about 48-50 % of pixels (3 LOL-style images, measured with
`tools/step0_wavelet_check.py`); the learned baseline L is below max-RGB in 0.1-0.5 %. The envelope removes that by construction.
Whether it beats plain max-RGB is not known yet; that is what the two runs test.

Checked on CPU: flag off gives bit-identical output and 148,684 parameters; the torch db6 low-pass matches pywt in the interior
(max difference 8e-7 at levels 2 and 3; 0.03 at the border, replication padding instead of symmetric); flag on removes the illumination head
(139,403 parameters, 9,281 fewer), L0 >= max-RGB, forward/backward run with finite gradients.
Not checked: training results.

Commands (same data, epochs and seed as the baseline; add whatever the other runs used):
```
python train.py --analytic_L maxrgb   <same args as the baseline>
python train.py --analytic_L envelope --wavelet_level 3   <same args as the baseline>
python inference.py --checkpoint <run>/best.pth --analytic_L envelope --wavelet_level 3 --input ... --output ...
```
`evaluate.py` has no ablation flags (it builds the paper network only), so use `inference.py` or the training log for A7.
