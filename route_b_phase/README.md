# route_b_phase: baseline model + noise and brightness consistency

Built on `fixing_model_phase` (the old start state F = (2/pi) atan(psi * L_s), the same U-Net, the same five losses, the same exposure hold).
Route A's start state is NOT used here, so the only change against the baseline is the two rules below.
The idea (extra forward passes on altered copies of the same image, output must stay the same) is inspired by NSMLIE (neighbour sampling and
consistency) and S2UNet (noise consistency); the construction here is our own: synthetic noise instead of neighbour sampling, and a brightness copy instead of mix-up.

## What is new (per training step, for a batch `I`)
1. Main pass: `f(I)` gives R, L; losses L1..L5 exactly as in the baseline.
2. Noise copy `In = clamp(I + s * sigma_c * N(0,1), 0, 1)`; `s ~ U(0.5, 1.5)` per image, `sigma_c` = Immerkaer noise estimate of the RGB channels.
   `f(In)` rebuilds the whole start state (sigma_hat, bilateral width 4*sigma_hat, F) from `In`.
3. Brightness copy `Ib = g * I`; `g ~ U(0.4, 1.0)` per image; its start state is also rebuilt.
4. `R_ref = R of the main pass, no gradient`.
5. Noise rule `LN = mean |match(R of In) - R_ref|`, brightness rule `LB = mean |match(R of Ib) - R_ref|`.
   `match(x)` scales x so its mean luma equals the mean luma of `R_ref` (per image).
6. `L_total = w1*L1 + ... + w5*L5 + w_noise*LN + w_bright*LB`.
   `w_noise`, `w_bright` are set ONCE before training by the same gradient-balance rule as `w4`: `w_x = ratio * w3 * |grad L3| / |grad Lx|` at the start state (no hand tuning).
7. Test time: `f(I)` with exposure hold, as in the baseline. The copies are used in training only.

## Choices that are ours, not from the plan text (disclose / review)
- The two rules compare images after matching the mean luma. Reason: the start state brightens a darker image less on purpose (F depends on the image), so an
  absolute comparison would fight that design. Consequence: the rules do not teach brightness invariance of the exposure itself, only of structure and colour.
- `sigma_c` is the Immerkaer estimate per colour channel (averaged); the estimate over-counts texture, so s = 1 means roughly "as much extra noise as the estimate".
  Real dark-image noise is not plain Gaussian (signal dependent, partly correlated: we measured 0.34 between neighbouring sampled pixels), so transfer is a hypothesis.
- `In` is clamped to [0,1], which biases very dark pixels upward a little; the luma matching removes the global effect.
- The target `R_ref` comes from `I`, which already holds its real noise: the noise rule teaches robustness to EXTRA noise; it does not by itself remove noise already in `I`.
- L1 distance is used for both rules (same family as the other losses).
- `w_noise` and `w_bright` are balanced on random noisy/bright copies, so they differ slightly between runs (about 0.46 to 0.47 in tests); w4 and w5 are deterministic. They are saved in `config.json`.
- Cost: 3 forward passes per step (about 3x training time).

## Run (Kaggle, one cell)
```python
import os
if not os.path.exists("/kaggle/working/SSL_LLIE"):
    !git clone -q https://github.com/Gaurav8917/SSL_LLIE.git /kaggle/working/SSL_LLIE
%cd /kaggle/working/SSL_LLIE
!git pull -q
LOL = "/kaggle/input/datasets/soumikrakshit/lol-dataset/lol_dataset"
!python -m route_b_phase.train --lol_dir {LOL} --out_dir /kaggle/working/route_b_run
```
Check on CPU first: `python -m route_b_phase.smoke_test`.
Inference and weight export work as in `fixing_model_phase` (`python -m route_b_phase.inference --checkpoint <run>/best_eval15.pth ...`).

## Comparison to make (same selection rule, one run first, no seed fixed)
Baseline `fixing_model_phase` (120 epochs): best epoch 107 = 20.0230 / 0.7483; last epoch 120 = 20.0173 / 0.7479.
Keep the change only if PSNR >= +0.10 dB and SSIM >= +0.005 (best-vs-best and last-vs-last); a barely passing run is repeated.
Disclosures as for the baseline (eval15 monitored; best checkpoint selected on eval15; last epoch reported next to it), plus the choices above.
