# Phase 6: enhancement inside R (designed step by step with the user, 2026-12-13)

Pipeline (each step is a decision made in the design talk; [interim] = not tuned or verified):
1. Input = the original low-light image (no synthetic noise).
2. L0 = max(R,G,B).
3. sigma_hat = Immerkaer noise estimate of L0 only; sigma_r = 4 * sigma_hat (same [0,1] scale as L0).
4. L_s = bilateral(L0), radius 4 and sigma_s 2 [interim], per-image sigma_r.
5. F = histogram equalisation of L_s (base code function).
6. R0 = I / max(L0, eps).
7. R_start = R0 * F, L_start = L0 / max(F, eps), both in [0,1] (eps = 1e-4).
8. Small U-Net with residual blocks (base 12, 3 levels, 128,872 parameters), input (R_start, L_start), output corrections (dR, dL), last conv zero-initialised.
9. R = Pi(R_start + dR), L = Pi(L_start + dL), straight-through projection to [0,1].
10. L1 = mean |R*L - I|, weight 1 (base).
11. L2 = mean |max_c R - F|, weight 0.15 (base lambda_1).
12. L3 = smoothness of L weighted by exp(-theta * mean-filtered |grad R|), theta 0.1, weight 0.1 (base); weight detached [interim].
13. L4 = x*exp(-lambda x) smoothness of R (paper form, Version B settings [interim]); w4 calculated once from start-state gradients (balance.py), then fixed.
14. The enhanced image is R, not R*L.

Not exact at the start where L0 / F > 1 (L is limited to 1); `start_exact_fraction` reports it.
Data: `--crop_mode resize` (default, base-code behaviour: whole image resized) or `random_crop` (native resolution, random crops).
Diagnostic switches (all OFF by default = the agreed design): `--rec_loss charbonnier` (smooth form of L1 and L2), `--out_bound b` (corrections limited to b*tanh(d/b)), `--grad_clip g`.
Run `python -m phase6.tests.test_phase6` (20 tests). Train: `python -m phase6.train ...`; only calculate w4: add `--calibrate_only`.
No result on LOL exists yet: everything above is checked on synthetic images only.

First real run (P6_s42, 30 epochs planned): PSNR stayed at the start-state value 15.200; the network made no useful correction.
Diagnostics (4 val images): free per-pixel corrections lower the loss by 45% (so the loss does not pin the start), the network stays at zero correction, lr 1e-2 diverges.

## Target switch (step 5)
`--target he` (default) is the histogram equalisation of L_s. `--target arctan` uses F = (2/pi) * atan(psi * L_s) with
psi = 10 + (1 - mean(L0)) / mean(L0) per image (Eq. 7-8 of Singh & Bhandari 2025, checked on the PDF page).
No-training comparison on the 50 validation images (resize 256, reference used for monitoring only): HE 15.200 dB / 0.5463,
arctan 16.814 / 0.5909; start state exact on 99.99% of pixels with arctan (HE 98.45%). Not yet verified: behaviour after training.

## L1 tolerance (`--rec_tol`)
`--rec_tol t` makes L1 = mean(max(|R*L - I| - t * sigma_hat, 0)); sigma_hat is the per-image Immerkaer estimate (same intensity scale as I).
Default None = plain L1. Chosen value D1: t = 4 (same band width as sigma_r = 4 * sigma_hat; a reasoned choice, not tuned).
Why: no-training test on the 50 validation images (arctan target, w4 = 0.0291). With plain L1 the total loss was higher for every
smoothed state than for the start state, although PSNR/SSIM were higher. Smoothing the colour ratios R0, renormalising to max channel 1 and
multiplying by F (anchor kept): plain L1 delta +0.00037 / +0.00068 / +0.00108, with t = 4 delta -0.00023 / -0.00042 / -0.00052 (bilateral range 0.05 / 0.10 / 0.20),
PSNR 16.866 / 16.934 / 17.032, SSIM 0.647 / 0.699 / 0.746 (start 16.814 / 0.5909). This says nothing about whether training reaches such states.
w4 is unchanged by this switch (its rule uses L3 and L4 only), but the L1 gradient at the exact start is now 0.

## Loss 4 form switch (`--r_smooth`)
`--r_smooth xexp` (default, decision 2a) or `--r_smooth tv` (plain total variation of R, diagnostic). Added after free per-pixel optimisation
of the designed loss gave a WORSE image than the start (8 validation images: PSNR 17.653 -> 17.490, SSIM 0.610 -> 0.559), also with lambda 1 and 0.5.
On R_start, pixels with W < 0.05 are 19.8% of the pixels but 2.2% of the L4 value (W = weight of xexp_smoothness). w4 must be recalculated (8b) for a new form.

## Output colour balance (`out_color_balance`)
`gray_world` (default `none`): `enhance()` scales each colour channel of R by mean_all / mean_c (per image) and clamps. Reference-free, output only, not used
in training; `evaluate.py --out_color_balance gray_world` applies it to a finished run. Measured without it in the code (3 seeds, `best.pth`, 50 validation images):
PSNR(RGB) 17.959 / 17.670 / 17.678 -> 18.261 / 18.046 / 18.065, SSIM(RGB) +0.002. The G channel is about 7% too bright in all three seeds (median needed gain 0.93).
Assumes the scene averages to grey, so it can hurt on scenes with a strong dominant colour.

## Colour-only gray-world (`out_color_balance gray_world_luma`)
Gray-world, then every pixel is rescaled back to its own BT.601 luma, so only the colour changes. Measured without it in the code
(3 seeds, `best.pth`, 50 validation images, mean): none 17.769 / 0.7434 (Y 20.348 / 0.8043); gray_world 18.124 / 0.7455 (Y 20.142 / 0.7995);
keep pixel luma 18.255 / 0.7491 (Y 20.346 / 0.8042). Plain gray_world lowers the Y metrics; the luma-keeping version does not.

## Cored detail (`out_detail cored`)
Diagnostic first (exposure-free luma, 3 seeds): the trained output R keeps only 32.5% of the reference's strong-edge gradient (R_start: 92.4%),
fine-detail energy 0.0273 vs reference 0.0621 and R_start 0.0747; flat-area detail 0.0169 vs reference 0.0282 (R_start 0.0501 = grain).
Detail is not hiding in L (L's fine-detail energy fell 0.1043 -> 0.0786). So the blur appears in training (TV on R).
`enhance()` with `out_detail=cored` adds soft_threshold(R_start - gaussian(R_start, detail_sigma=2), T) to R, T = detail_k * sigma_hat * F / L0 (detail_k = 4,
the same band as sigma_r; both constants fixed before looking, no other value tried), then clamps. T is an approximation of the amplified input noise. Image only, not used in training.
Measured (3 seeds, mean, 50 validation images, with colour-only gray-world after it): 18.255 / 0.7491 (Y 20.346 / 0.8042) -> 18.347 / 0.7604 (Y 20.482 / 0.8171);
edge kept 0.325 -> 0.439 (reference 1.000); flat-area detail 0.0169 -> 0.0173. Not verified: per-seed gains; behaviour on eval15.
Same variant without coring (k = 0): edge kept 1.018 but flat detail 0.0518 and SSIM(RGB) 0.5885 (grain).
`evaluate.py --out_color_balance gray_world_luma --out_detail cored` applies both to a finished run.

## Loss 4 form `tanh_tv` (`--r_smooth tanh_tv`, `--r_smooth_c`)
L4 = mean(c * tanh(|dx R| / c)) + mean(c * tanh(|dy R| / c)), c = r_smooth_c * sigma_hat * F / max(L0, eps) per pixel (detached; r_smooth_c = 4,
fixed by reasoning: the same band as sigma_r and detail_k, not tuned). Small gradients (< c) are pulled like total variation (gradient 1),
large gradients (> c) are almost free, so strong edges are not flattened. Why: with plain TV the trained R keeps 32.5% of the reference's strong-edge
gradient (R_start 92.4%), see the cored-detail section. c is an approximation of the input noise as the pipeline amplifies it; not verified.
w4 must be recalculated (8b) for this form. Synthetic check only so far (tests; a 2-epoch CPU run trains and w4 = 0.2221 on 32 synthetic images);
nothing measured on LOL yet. Default stays `xexp`.

## Luma/chroma findings and two new switches
Diagnostic (exposure-free, 3 TV seeds, 50 validation images; ratios to the reference): R_start has fine-detail energy luma 1.20x, chroma 3.77x, and in the
reference's flat areas luma 1.78x, chroma 5.6x -> its grain is mostly colour noise. The trained R (plain TV) has chroma at about the reference level (0.85x, flat 1.04x)
but luma at 0.44x (flat 0.60x): luma is over-smoothed. The per-channel detail step (`cored`) raises chroma detail 23% and luma detail 13%.
Crops (val[0], val[1]) show the blur and, for val[1], blue edges and a blue cast that already appear with the colour-only step (`gray_world_luma`): gray-world
over-corrects that scene (white tissue becomes blue). Not measured how many of the 50 images look like that.

`out_detail cored_luma`: the detail of the luma of R_start only (same T = 4 sigma_hat F / L0, sigma 2), added equally to the three channels.
3 seeds with the colour-only step after it, mean: 18.330 / 0.7574 (Y 20.455 / 0.8133), chroma detail 0.0189 (equal to colour-only), edge kept 0.417;
`cored`: 18.347 / 0.7604 (Y 20.482 / 0.8171), chroma 0.0223, edge kept 0.439; colour-only: 18.255 / 0.7491 (Y 20.346 / 0.8042). SSIM(RGB) per seed with cored_luma:
0.7671 / 0.7474 / 0.7578. It does not restore edges (the luma of R_start is itself noisy).

`--r_smooth split`: L4 = plain TV of the two chroma channels (B - Y, R - Y; mean of the two) + tanh_tv of the luma Y = 0.299 R + 0.587 G + 0.114 B
(same c = 4 sigma_hat F / L0, weights 1 : 1, one w4 from the 8b rule). Reason: chroma is already at the reference level, luma is over-smoothed.
Only synthetic checks so far (tests; 2-epoch CPU run trains, w4 = 0.1071 on synthetic images). Nothing measured on LOL.

## Training without a validation split (`--val_count 0`)
Trains on all images of `--train_dir` (standard LOL protocol: all 485 of our485, test on eval15). No validation loss, so no `best.pth` and no PSNR lines;
use `last.pth` (on the 435-image runs the last epoch was within 0.01 dB of the best one on validation, seed 42: 18.059 vs 18.055). The panel every `--show_every`
epochs then shows a TRAINING image (`--show_image NAME`, default the first training image), with its reference; it is not an unseen image.
The base code trains 120 epochs, batch 16, images resized to 256x256, no augmentation (basepaper/README.md, config.py).

## Watching a test set during training (`--test_low_dir`, `--test_high_dir`, `--test_size`)
With these given, every epoch the whole test set (e.g. eval15, `--test_size 0` = native size, as the base `evaluate.py`) is scored and added to the epoch line as
`| TEST(native) PSNR(RGB) .. SSIM(RGB) .. PSNR(Y) .. SSIM(Y) ..` (also in train_log.txt), and every `--show_every` epochs the panel prints PSNR/SSIM of the panel image itself (`this image: ...`, at the size the model sees:
256x256 in the resize recipe). Display only: nothing is chosen from these numbers; with `--val_count 0` the model that counts is the last epoch.
`--show_low_dir/--show_high_dir/--show_image` put one image of another folder (e.g. eval15 `778.png`) into the panel.


## Optional cosine learning-rate schedule

`--lr_schedule cosine` (default `none` = constant lr, as in every earlier run). The lr falls from `--lr` to `--lr_min` (default 0) over all epochs, stepped once per epoch; each epoch line then ends with the lr used in that epoch.
Reason: a random-crop run (constant lr 3e-3) was healthy until epoch 28 of 30 and then collapsed (TEST PSNR(RGB) 4.7). The cause is not proven; the schedule is one remedy to test. Also: the epoch line now shows a display-only warning when L_total grows more than 2x from the previous epoch.


## Measurement before the gradient-keeping term (Option A)

`python -m phase6.diag_gradkeep --checkpoint <run>/last.pth --low_dir .../eval15/low --high_dir .../eval15/high` (native size). Nothing is trained or chosen.
Option A (not built as a loss yet): term = mean( M * relu( g(Y_start) - g(Y) ) ), Y = BT.601 luma, g = absolute difference to the right and lower neighbour, M = 1 where g(Y_start) > tau, tau = r_smooth_c * sigma_hat * F / L0 (the same noise scale as tanh-TV / split).
The script prints: share of pixels in M; mean luma gradient inside M for R_start, R, reference; share kept; the term for R and for the reference; mean gradient outside M. The reference only gives a rough scale.


## KAN-lite bottleneck (switch, off by default)

`--bot_block kan` (default `res`): the bottleneck ResBlock becomes y = x + conv3x3(SiLU(x)) + conv1x1(RBF(tanh(x))), with `--kan_grid` 5 Gaussian bumps per channel on a fixed grid over [-1, 1].
Parameters 119,656 (default 128,872). The last convolution stays zero-initialised, so training still starts at the start state.
It is a KAN-style block, not a full KAN-conv (a spline on every kernel element would need about 5x the parameters of this layer).
Test plan (fixed in advance): resize 256, cosine, 30 epochs, split loss, all 485 images, seeds 42 / 43 / 44 for both the baseline and the KAN-lite model; keep it only if the mean gain over the three seeds is clearly larger than the seed spread.


## Loss 5: edge keeping (switch, off by default)

`--edge_keep true`. Luma Y = BT.601 luma, g = |difference to the right / lower neighbour|, tau = r_smooth_c * sigma_hat * F / L0 (the noise scale of tanh-TV / split), M = 1 where g(Y_start) > tau.
L5 = sum over M of relu(g(Y_start) - g(Y)) / (number of pixels in M), both directions together. Only a lost edge costs; a stronger edge is free. Y_start, M and tau carry no gradient.
At R = R_start the term and its gradient are exactly 0 (relu, not clamp), so the start state stays a rest point.
Weight (rule fixed in advance, `balance.set_w5`): 8b cannot be used (zero gradient at the start). At R_start blurred with a Gaussian of sigma 1, set w5 = w4 * |grad L4| / |grad L5| (needs w4). Stored in config.json.
Why: on eval15 the model keeps 63 % of the strong luma edge strength of R_start (reference 80 %), and when that fell to 43 % (Lorentzian luma) SSIM(RGB) fell by 0.008.
Test plan and gate (fixed before running): resize 256, cosine, 30 epochs, split loss, seeds 42/43/44, against the baseline mean 19.568 / 0.7597; keep only if the mean SSIM(RGB) gain is above 0.005 and the mean PSNR(RGB) loss is below 0.05 dB.


## Loss 6: brightness keeping (switch, off by default)

`--bright_keep true`. L6 = mean over the batch of (mean BT.601 luma of R - mean BT.601 luma of R_start)^2, per image; R_start carries no gradient. Reference-free: it holds the formula's exposure and only removes the network's own brightness drift. Local patterns with the same mean cost nothing.
At R = R_start the term and its gradient are exactly 0, so the start state stays a rest point.
Weight (rule fixed in advance, `balance.set_w6`): at R_start shifted up by +0.05 (all channels), set w6 = w4 * |grad L4 at R_start| / |grad L6|. Stored in config.json.
Why: `diag_exposure` showed the network lifts mean luma by +0.028 (R_start 0.468 -> R 0.496; reference 0.453), in all 15 eval15 images; `diag_rescale` (R rescaled per image to R_start's mean luma, no training) gave PSNR(RGB) 19.588 -> 20.049 and SSIM(RGB) 0.7611 -> 0.7638 for the seed-42 baseline model.
Test plan and gate (fixed before running): resize 256, cosine, 30 epochs, split loss, seeds 42/43/44, against the baseline mean 19.568 / 0.7597; keep only if the mean PSNR(RGB) gain is above 0.30 dB and the mean SSIM(RGB) is not below 0.7577. Afterwards run `diag_rescale` on one L6 model: if L6 works, the rescale gain should be close to 0.


## Output step: exposure hold (switch, off by default)

`--out_exposure hold` (train.py, stored in config.json) or `python -m phase6.evaluate ... --out_exposure hold` on any existing checkpoint (override). Per image: R <- clamp(R * mean_luma(R_start) / mean_luma(R), 0, 1), BT.601 luma, R_start clamped to [0, 1]. First output step (before the detail / colour steps). Reference-free and without a parameter.
It copies the formula's exposure; R_start's own exposure error stays (mean |error of the image mean| 0.075 on eval15). Clipping can occur where the gain is above 1.
Why: the trained network lifts mean luma by +0.028 (diag_exposure), and rescaling it back (diag_rescale, no training) gave PSNR(RGB) / SSIM(RGB) on three baseline seeds: 19.588/0.7611 -> 20.049/0.7638, 19.557/0.7593 -> 20.011/0.7619, 19.558/0.7587 -> 20.019/0.7617 (mean 19.568/0.7597 -> 20.027/0.7625).
Disclosure for the paper: this idea came from diagnostics that read the eval15 reference (diag_exposure, diag_rescale); eval15 is also the comparison set. Training Loss 6 (--bright_keep) to learn the same thing did not work (mean 19.266/0.7509 over 3 seeds).


## Current recipe and results (2026-12-13)

Decision (user): keep Loss 5 (edge keeping) as part of the model and the exposure hold as an output step; report BOTH evaluation resolutions. The code defaults stay as before (both switches off); the recipe sets them:

    python -m phase6.train ... --epochs 30 --lr 3e-3 --lr_schedule cosine --grad_clip 1.0 --target arctan --rec_tol 4.0 --r_smooth split --crop_mode resize --val_count 0 --edge_keep true --out_exposure hold

eval15, RGB, last epoch (nothing chosen from eval15), 3 seeds (42 / 43 / 44), mean PSNR / SSIM:

| setting | native size | resized to 256 |
|---|---|---|
| baseline (split loss), no hold | 19.568 / 0.7597 | seed 42 only: 19.567 / 0.7906 |
| baseline + hold | 20.027 / 0.7625 | 20.165 / 0.7918 |
| + Loss 5, no hold | 19.626 / 0.7619 | not run |
| + Loss 5 + hold | 20.054 / 0.7665 | 20.179 / 0.8057 |

Per-seed SSIM gain of Loss 5 (with hold) at 256: +0.0152, +0.0133, +0.0133; PSNR change +0.052, -0.009, -0.003 dB. At native size the pre-set gate (mean SSIM gain > 0.005 without hold) was NOT met (+0.0022); the decision to keep it was taken after seeing the 256 results.
Other results: Loss 6 (--bright_keep, trained brightness anchor) 19.266 / 0.7509 native, 3 seeds (worse; dropped). Paper S2UNet: 20.43 / 0.788 (scoring resolution and RGB/Y not stated in the paper).
Disclosure for the paper: eval15 was monitored every epoch; exposure hold, Loss 5 and the choice of resolutions were motivated by diagnostics or results read on eval15 (it is also the comparison set).


## Attention (switch, off by default)

`--attention sc`: a simplified spatial-channel attention block (S2UNet's ID-module form: out = x * Wc * Ws; Wc = channel MLP on global average, C -> C/4 -> C, sigmoid; Ws = one 7x7 conv C -> 1, sigmoid) after each encoder level (12, 24, 48 channels) and after the bottleneck (48). Written from the description in the paper. +9,301 parameters (138,173 in total, against 128,872; the S2UNet reimplementation has 148,684). The last convolution stays zero-initialised, so training still starts at the start state.
Why: the paper's own ablation shows -1.21 dB PSNR without attention (inside its own model; no promise for ours).
Test plan and gate (fixed before running): seed 42 only first; resize 256, cosine, 30 epochs, split loss, edge_keep on; scored with hold at native AND at 256, against the same seed without attention (native 20.107 / 0.7696, 256 20.237 / 0.8085). Keep only if PSNR(RGB) gains >= 0.10 dB at both resolutions and SSIM(RGB) does not fall by more than 0.002 at either. Then 3 seeds.

## Coherence-gated smoothness (`--smooth_gate coherence`, option C; 2026-12-13)
Why (measured, eval15, authors' protocol, exposure matched to the reference as a diagnostic): the remaining gap to S2UNet is achromatic spatial error
(luma energy 0.01047 vs 0.00708); 85% of the error lies below the 90th percentile of the reference's gradient; our medium band keeps 0.60 of the reference
gradient (S2UNet 0.70). Colour (saturation oracle -0.14 dB / +0.002 SSIM) and exposure (both models lose >3 dB, equally) are not where S2UNet is better.
Guess, not verified: the luma part of Loss 4 removes real fine detail together with grain.
Change: the luma tanh-TV of Loss 4 (`split`) is weighted per pixel by a = 1 - coherence of the structure tensor of the luma of R_start (detached).
`structure_coherence`: central differences, J = Gaussian(gate_sigma 2) of [gx^2, gx gy; gx gy, gy^2], coh = sqrt((Jxx-Jyy)^2 + 4 Jxy^2) / (Jxx + Jyy + floor^2),
floor = sigma_hat * F / L0 (the amplified noise, c / r_smooth_c). The chroma TV is unchanged. Default off. w4 (rule 8b) and w5 are recomputed from the gated L4.
Measurement first (no training, `diag_coherence`; reference only names the bands): go on only if the mean gate in the reference's median-90% band is at least
0.10 lower than in its below-median band. Then ONE seed-42 run, scored with `eval_official`: keep only if PSNR rises >= 0.10 dB and SSIM >= 0.005 over
edge-keep + hold seed 42 (20.0997 / 0.7664). Not verified: all of this on real data.

## Loss 7: noise consistency (`--consist true`; 2026-12-13)
Why: coherence gating failed its pre-set rule (gate difference +0.049 < 0.10), the eval15 curve of the edge-keep run is flat after epoch ~16-20 (so more epochs of the same loss are not
expected to help; not tested), and S2UNet's own ablation (paper text) shows its consistency loss is worth 0.29 dB / 0.027 SSIM on LOL (20.14 / 0.761 without Lcon; Gaussian instead of Poisson noise
20.22 / 0.771). That is the size of our gap (0.33 dB / 0.021 SSIM). The idea comes from S2UNet and must be said so in the paper; this version is ours: noise at the image's own estimated level
(Immerkaer sigma_hat of max-RGB, reference-free), no gamma pair, one-sided detached target, no change to the architecture.
Change: per step the model also runs on I' = clamp(I + n), n ~ N(0, sigma_hat^2 * I_c / mean(I)) ("signal", default; "gauss" = sigma_hat^2), fresh noise each step.
L7 = mean | R(I') - R(I).detach() |. Weight (rule fixed in advance, same form as w5/w6): w7 = w4 |grad L4| / |grad L7| at the start state of the noisy input (R_start(I') against R_start(I)),
fixed seed; (synthetic smoke run printed w7 = 0.47; real value is printed by train.py). Cost: two forward passes per step. Validation loss uses a fixed noise seed.
Gate (before the run): ONE seed-42 run, same recipe as the edge-keep run (+ `--consist true`), scored with `eval_official --out_exposure hold`; keep only if PSNR >= +0.10 dB and SSIM >= +0.005
over 20.0997 / 0.7664 (edge keep + hold, seed 42). Not verified: everything on real data. The sign of the effect on our architecture is unknown; S2UNet's ablation is on its own network.

### Loss 7 result (seed 42, 2026-12-13): FAILED the gate and the run was unstable
`--consist true`, signal noise, w7 = 0.4539 (rule). Authors' protocol with hold: 16.7752 / 0.6755 vs 20.0997 / 0.7664 without L7 (-3.32 dB, -0.091 SSIM). Not kept.
Log: normal to epoch 5 (eval15 18.99 / 0.670), then PSNR(RGB) fell to 11.0 at epoch 6 (L_total x3), partly recovered, and oscillated between about 12 and 17 dB until the end.
L2 (anchor) rose from epoch 3 on and ended at 0.080 (baseline 0.009); L7 fell 0.0203 -> 0.0098. Hypothesis "the noisy start is brighter, so L7 fights the anchor" was TESTED (`diag_consist_bias`, 32 training images)
and NOT supported: F ratio noisy/clean 1.002 (signal) / 1.005 (gauss), luma of R_start 0.996 / 0.999; sigma_hat is only 0.0022 on average. The cause of the instability is unknown.
One seed, one design: this does not show that noise consistency cannot help, only that this version, on this recipe (lr 3e-3), does not train stably.

### Loss 7: check of the "cheating" hypothesis (`diag_consist_check`, eval15 low images, native, signal noise at own sigma_hat) - NOT confirmed, L7 dropped
baseline (edge keep) vs L7 model: clipped pixels in R 0.04% vs 7.54%; mean |R - R_start| 0.0485 vs 0.1449; network noise / formula noise 0.37 vs 0.52; luma std of R 0.190 vs 0.263 (R_start 0.196);
mean luma of R 0.493 vs 0.560 (R_start 0.468). The L7 model clips many pixels and drifts bright, but its contrast is HIGHER and it passes MORE noise (noise and contrast both rose ~1.4x), so
"it satisfies L7 by compressing / ignoring the input" is not supported. The cause of the instability stays unknown (the observed drift is not the direction L7's own gradient pushes).
Agreed limit: one verification and one redesign; verification did not confirm, so no redesign. L7 stays off (switch kept).

### Noise-corrected statistics targets (LA local std, LB gradient distribution): FAILED the pre-set rule, not built (`diag_detail_targets`, eval15, native)
Mean local std (7x7) / reference: R_start raw 1.26, Lee target 0.42, ours 0.80, S2UNet 0.88. Gradient: corrected 0.42, ours 0.69, S2UNet 0.72; Wasserstein-1 to the reference's gradient distribution: corrected 0.0579, ours 0.0330, S2UNet 0.0320.
The variance subtraction is ill-conditioned: in the medium band the implied noise scale (0.116) is almost the whole local std of R_start (0.122), so the target is far too low. Also: ours and S2UNet have almost the same gradient distribution,
so the amount of detail is not the main difference.
CORRECTION of an earlier statement: "85% of the error lies in the weak/medium gradient bands" is not evidence of a lack of detail there. Those bands are 90% of the pixels, so 85% of the error is proportional, not concentrated.
