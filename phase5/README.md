# phase5: prior-anchored decomposition (proposal v4)

Decomposition-only step of the Phase 5 proposal v4 (v4 sections 1-4 and 9; section 6 optional, off by default), built on the SSL_LLIE base code.
The proximal networks, attention modules, Poisson re-noising, loss helpers (`l1`, `max_rgb`, `spatial_gradients`,
`histogram_equalize`), PSNR/SSIM and checkpoint helpers are imported from `basepaper/s2unet` (the S2UNet replication, paper
method only); nothing in `basepaper/` or `ablation/` is changed. Self-supervised: the loss uses only low-light images.

## What is implemented, and where

| v4 | Rule | Code |
|---|---|---|
| 1 | Two views V1 = I + n1, V2 = I + n2 (Poisson, s = 1000); the network sees the noisy view at the start and in every stage; every reconstruction target is the original I; two-view consistency = mean abs(R1-R2) + mean abs(L1-L2); no Noise2Noise name | `losses.make_views`, `losses.Phase5Loss`, `train.py` |
| 1 | Option D8-t: a view is left clean with probability p | `--clean_view_prob` |
| 2 | (R_0, L_0) = (Pi[0,R_max](R_init + d_R tanh z_R), Pi[eps_L,1](L_init exp(d_L tanh z_L))); last convs zero-initialised, so R_0 L_0 = I exactly at the start, including boundary pixels; same projection after every proximal step; fraction pushed outside each bound is logged every epoch: `clip_R_lo`, `clip_R_hi`, `clip_L_lo`, `clip_L_hi` (mean over the start and all stages) and `clip_R_start`, `clip_L_start` (start only; v4: if it exceeds a few percent, reduce d_R or d_L, which is a manual step here) | `model.Phase5Net` |
| 3 | R and L updates are exact minimisers of the damped objectives (eps = 1e-4); one learnable tau per stage and variable (2T = 6), sigmoid | `model.Phase5Net.forward` |
| 4 | Noise-weighted TV: w_c = sqrt(a sg(R_c) sg(L) + b) / (sg(L) + eps), per-image mean normalisation, per channel, a = 1e-3, b = (1/255)^2/12; the four ablation rows are `--tv_weight {detached_per_channel (default), uniform, one_minus_L, unit_reflectance}` | `losses.noise_weight`, `losses.weighted_tv` |
| 9 | 50 images of our485/low held out for validation (monitoring and `best.pth`); the external test set is evaluated only after training, for `last` and for `best_on_validation`, and nothing is chosen from it | `data.make_split`, `train.py` |

## Anchor terms taken from the S2UNet base code (not in v4)

A first version had only the v4 terms (reconstruction, two-view consistency, TV, penalty). These ask only R*L = I, so the
brightness can move freely between R and L; on CPU test data L went to 1 (R = input) or to the floor 0.05 (R flat and bright).
Fix, from `basepaper/s2unet/losses.py` (same helper functions, weights from `basepaper/config.py`, checked by a unit test):
- `L_il` (Eq. 17, `--w_il` 0.01): final L close to max-RGB of the original image.
- `L_R` entropy part (Eq. 15, `--lambda_entropy` 0.15): max channel of R_k close to histogram-equalised max-RGB, omega_k = 0.3 / 1.
- `L_s` (Eq. 16, `--lambda_ls` 0.1, `--theta` 0.1): edge-aware smoothness of L_k, weights from the detached gradient of R_k.
The gradient part of Eq. 15 is not used: v4 section 4 replaces it by the noise-weighted TV. Set a weight to 0 to switch a term off.

Second cause found on CPU: the hard clamp (the projection) gives zero gradient outside its bounds, so a saturated L-Prox output
(all pixels at 1 or at the floor) could never come back. `--projection straight_through` (default, interim): clamp in the forward
pass, gradient passes. `--projection hard` is the plain clamp. The S2UNet base code has no clamp at all.

Balance note: the base code SUMS the reconstruction over stages 1..T; phase5 AVERAGES it over the start and the stages (`rec_all_states`),
while the anchors are summed over the stages as in the base. So the anchors are about 3x stronger relative to reconstruction than in
S2UNet. This is the balance that was tested on CPU; it is not tuned. The exact start is exact for views inside [0, R_max]
(a noisy view slightly outside is clamped by `analytic_start`).

Gain view (v4 section 6): the loss formulas are implemented (`--w_eq`, default 0 = off). G (smooth random gain in [0.3, 1]) and
the mask m_eq (G * sg(L(V1)) >= eps_L) are interim because v4 defers them to v3. Costs a third forward pass.

## Interim values: NOT from v4

v4 says everything it does not list "still stands" from v3. v3 was not available, so these are placeholders, marked `[interim]` in `config.py`:

- **Analytic start (R_init, L_init):** v3 section 1 (three-filter, equal-weight) is not implemented. The interim start is the A7 max-RGB one: L_init = clamp(max(R,G,B), eps_L, 1), R_init = clamp(I / L_init, 0, R_max). `--init three_filter` raises an error on purpose.
- **eps_L = 0.05**, **R_max = 2** (v4 decision 2 gives the range [0, 2]); d_L = d_R = 1 (v4 lists {0.5, 1, 2} as an ablation); tau init 0.5; T = 3 stages, 32 channels (S2UNet values).
- **Loss weights** (v4 gives none): rec 1.0, cons 1.0, tv 0.1, penalty on R above 1: 0.1 with the form mean(relu(R - 1)).
- Reconstruction is applied at the start and after every stage (as S2UNet does); `--no_rec_all_states` uses the last stage only.
- Branch input: the view only (not R_init / L_init). The weight's `eps` reuses 1e-4.
- Output at test time: R_T clipped to [0, 1]. The final C2 enhancement (L_enh) is not part of this step.
- Other choices not in v4: in each stage R is updated first and L then uses the updated R; TV and the penalty act on the final R of each view only; TV uses forward differences (zero at the last row and column); `kappa` of the `(1 - L)^kappa` row is 1.
- **Data pipeline:** every image is resized to patch_size x patch_size (bicubic, no crop, no augmentation), as in the `ablation/` runs, so a 600x400 LOL image changes aspect ratio. Validation and the final test use the same resize (`--test_size 0` = native).
- **Which 50 validation images:** a random draw with `--split_seed 0` (default) from the sorted file names; the list is saved in `split.json`.
- **Validation criterion:** PSNR(RGB) of clip(R_T) against the our485/high reference. R_T is the decomposition output, not a final enhancement.
- **Network and optimiser:** one branch (S2UNet CA/SA trunk) predicts both codes; proximal networks are the S2UNet ones, one pair per stage; AdamW lr 1e-3, weight decay 0.01 (also on the tau logits), batch 16, 120 epochs.
- **Note on tau:** at the exact start every stage update is a fixed point and the proximal networks start as identity, so the tau scalars receive almost no gradient at first (the verifier measured about 1e-9 on random input); they may move late or not at all.

## Not implemented in this step

Gain view as default (implemented but off, see above), the C2 enhancement stage and its prior (sections 7-8), the chroma / white-patch anchors (v3), the ELLIE metric, and the LOL-v2 overlap check (section 9).

## Run

From the repository root (see the Kaggle cells in the chat):
```
python -m phase5.train --train_dir <our485/low> --train_high_dir <our485/high> --out_dir <run> --seed 42
python -m phase5.evaluate --checkpoint <run>/best.pth --low_dir <eval15/low> --high_dir <eval15/high>
python -m phase5.tests.test_phase5
```
Differences from the earlier `ablation/` runs, on purpose: 435 training images (50 held out), `best.pth` is chosen on the
validation split and not on eval15 (an old best.pth in the same folder is never used), the progress picture shows the current model (also saved in `<run>/panels/`), and an
existing `train_log.txt` is moved aside instead of being appended to.

## v5 loss terms (added after fea338f)

Formulas are from the v5 plan, as given by the user. `--loss_set v5` is the default; `--loss_set s2unet_anchors` gives the old weights.

| term | weight | code |
|---|---|---|
| White-patch anchor: sum_k omega_k mean((AP(L_k) - AP(maxRGB(I)))^2), AP kernel 32 stride 16 | 1.0 | `white_patch_loss` |
| Chroma anchor on final R_T vs blurred original, masked, per-image normalised | 0.1 | `chroma_loss` |
| Dark-area denoising TV on R_k, stages k >= 1, weight sqrt(a sg(R) sg(L) + b)/(sg(L)+1e-4) | 0.05 | `dark_area_tv` |

Interim (not in the v5 text, my choices): omega_k = 0.3 for k < T and 1.0 for k = T (S2UNet base values); Gaussian kernel radius ceil(3 sigma) with reflect padding; gradient magnitude by forward differences; an image with an empty chroma mask gives 0; both views averaged. The chroma mask thresholds (0.05 and 0.02) are plan defaults still to be confirmed.
Assumption: in the v5 set, L_il, the entropy anchor and the final-R TV are OFF (v5 lists the white-patch anchor and the multi-stage TV instead). L_s keeps weight 0.1.
Not tested on LOL/GPU yet. Only 17 unit tests and a CPU smoke run.

## Three-filter start (`--init three_filter`)

L0 = max-RGB of the network input. L_init = clamp(mean of WLS(L0), bilateral(L0), multiscale Gaussian(L0), eps_L, 1), equal weights. R_init = I / L_init (exact, tested).
Files: `filters.py` (three filters), `init_decomp.py`. The saliency plan gives the filters but no numeric settings; all settings in `config.py` (`wls_*`, `bil_*`, `gauss_s*`) are [interim] and NOT tuned. WLS uses Farbman weights with a log(maxRGB + 0.01) guide, solved by 100 fixed CG steps (relative residual about 1e-2 at 256x256).
Default start stays `interim_maxrgb`; three_filter is opt-in. Not tested on LOL/GPU.
Not yet built: helper maps (Multinex, ELLIE M) as network inputs, enhancement L_enh, epoch-61 switch, checkpoint choice without ground truth.

## Helper maps, C2 enhancer, label-free checkpoint choice (added after c2ba55c)

Files: `maps.py` (Multinex-style maps + ELLIE M), `enhance.py` (hypotheses, prior, pyramid fusion, enhancer loss), `train.py` (schedule, selection).
- `--helpers multinex_ellie` adds 10 analytic channels (Y709, max, lightness, L2, Cb, Cr, r, g, S, M/4) to the first branch only. Default `none`. Exact start still holds (zero-init heads).
- Enhancer (v4 sections 7-8): H0..H4 in [L,1]; prior pi from W_L, W_c, W_S, H0 rule, floor 0.02; w = softmax(z + lambda log pi); 5-level pyramid fusion; L_enh = min(1, max(L_blend + rho, L_T)); output = clip(R_T * L_enh, 0, 1). R_T and L_T are detached, so no gradient reaches the decomposition.
- Schedule: decomposition only until epoch 60; enhancer joins at epoch 61 (`--enh_start`); lambda 1 -> 0.2 from epoch 61 to 90, then fixed. `--enhancer off` removes it. The enhancer is built last, so decomposition weights are identical with or without it for the same seed.
- Checkpoint (`--select val_loss`, default): best.pth = lowest label-free validation loss with FIXED noise (seeded). No reference image is used. Epochs 61-90 are not eligible (lambda changing); from epoch 91 the loss contains the enhancer terms and the comparison restarts. Until then best.pth is the best decomposition-only epoch. PSNR/SSIM are logged for monitoring only. `--select psnr` gives the old rule (uses ground truth).
- INTERIM (not in v4 / not available): H3 (exposedness gain), LE-curve iterations (4), the small weighting network, the enhancer loss (exposure 0.5 on 16x16 patches + TV of L_enh), Multinex lightness/colour-difference definitions, ELLIE eps 1e-3 and E^G = mean(E^L).
- Known small issues: E^G is a per-image mean, so training crops and full test images give slightly different M. The WLS solve (100 CG steps) runs on every forward with helpers on, which is slow.

## Version B: paper-style reflectance smoothness (`--tv_form xexp`)

Source: Zhang et al. 2021, arXiv 2103.00832, Eq. 7-8 (ICE-Net / RED-Net). Default stays `--tv_form tv` (Version A, unchanged).
Replaces the dark-area TV on R (every stage k >= 1, weight `w_tvk`, omega_k as before) by mean( x exp(-lambda x) ), x = W * N(|grad R|), W = N(|grad G(R)|), G = mean filter.
W has no gradient (as in the paper). Small x is pushed to 0 (noise, flat areas); x above 1/lambda is pushed up (edges sharpened).
INTERIM (the paper's main text gives no values): lambda = 2.0 (`--tv_xexp_lambda`), mean filter 5 (`--tv_mean_k`), N = local min-max over a 7x7 window with eps 1e-2 (`--tv_norm_k`). Window sizes must be odd. The noise-variance weight of Version A is not used in this form.
Not used from the paper: Poisson likelihood reconstruction (Eq. 6), the two-network design, W_I / W_R for the illumination loss (Eq. 9-11).
Not tested on LOL/GPU yet.
