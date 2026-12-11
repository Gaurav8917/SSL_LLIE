# phase5: prior-anchored decomposition (proposal v4)

Decomposition-only step of the Phase 5 proposal v4 (v4 sections 1-4 and 9), built on the SSL_LLIE base code.
The proximal networks, attention modules, Poisson re-noising, PSNR/SSIM and checkpoint helpers are imported from
`ablation/s2unet`; nothing in `ablation/` is changed. Self-supervised: the loss uses only low-light images.

## What is implemented, and where

| v4 | Rule | Code |
|---|---|---|
| 1 | Two views V1 = I + n1, V2 = I + n2 (Poisson, s = 1000); the network sees the noisy view at the start and in every stage; every reconstruction target is the original I; two-view consistency = mean abs(R1-R2) + mean abs(L1-L2); no Noise2Noise name | `losses.make_views`, `losses.Phase5Loss`, `train.py` |
| 1 | Option D8-t: a view is left clean with probability p | `--clean_view_prob` |
| 2 | (R_0, L_0) = (Pi[0,R_max](R_init + d_R tanh z_R), Pi[eps_L,1](L_init exp(d_L tanh z_L))); last convs zero-initialised, so R_0 L_0 = I exactly at the start, including boundary pixels; same projection after every proximal step; fraction pushed outside each bound is logged every epoch: `clip_R_lo`, `clip_R_hi`, `clip_L_lo`, `clip_L_hi` (mean over the start and all stages) and `clip_R_start`, `clip_L_start` (start only; v4: if it exceeds a few percent, reduce d_R or d_L, which is a manual step here) | `model.Phase5Net` |
| 3 | R and L updates are exact minimisers of the damped objectives (eps = 1e-4); one learnable tau per stage and variable (2T = 6), sigmoid | `model.Phase5Net.forward` |
| 4 | Noise-weighted TV: w_c = sqrt(a sg(R_c) sg(L) + b) / (sg(L) + eps), per-image mean normalisation, per channel, a = 1e-3, b = (1/255)^2/12; the four ablation rows are `--tv_weight {detached_per_channel (default), uniform, one_minus_L, unit_reflectance}` | `losses.noise_weight`, `losses.weighted_tv` |
| 9 | 50 images of our485/low held out for validation (monitoring and `best.pth`); the external test set is evaluated only after training, for `last` and for `best_on_validation`, and nothing is chosen from it | `data.make_split`, `train.py` |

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

Gain view and equivariance loss (v4 section 6, needs the gain field and mask from v3), the C2 enhancement stage and its prior (sections 7-8), the chroma / white-patch anchors, the edge-aware illumination smoothness, the ELLIE metric, and the LOL-v2 overlap check (section 9).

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
