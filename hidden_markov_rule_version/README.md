# hidden_markov_rule_version (2026-12-15)

Phase 6 (copied unchanged) + a reference-free Hidden Markov Random Field "rule" that says, per pixel, whether the luma gradient of R_start is
**noise / flat** or **structure**. Nothing is learned by gradient descent; the HMRF is solved per image by EM + mean field.
Nothing in `basepaper/`, `ablation/`, `phase5/`, `phase6/` is changed. With default switches this folder gives the same losses as `phase6/` (checked).

## The rule (`hmm.py`)
- Observation r = (gx^2 + gy^2) / s^2 of the luma of R_start; s = sigma_hat * F / L0 (the amplified noise, the same scale as Loss 4's c / r_smooth_c).
- State 0 (noise): r ~ Exp(mean 1) (follows from the noise model). State 1 (structure): r ~ Exp(mean mu), mu >= 4 (same band as sigma_r = 4 sigma_hat), mu and the prior pi are fitted per image by EM.
- Potts prior on the 4-neighbour grid (beta = 1), mean field, 8 sweeps x 3 EM rounds. Output q = P(structure), detached.
- Constants beta, sweeps, EM rounds, ratio_min are fixed by reasoning, NOT tuned. No reference image is used anywhere.

## Switches (both off by default)
| switch | effect |
|---|---|
| `--smooth_gate hmm` (needs `--r_smooth split`) | luma part of Loss 4 is weighted by 1 - q: less smoothing where the HMRF says structure. w4 (and w5) are recalculated by the usual rules. |
| `--edge_mask hmm` (needs `--edge_keep true`) | mask M of Loss 5 = (q > 0.5) instead of gradient > tau. |

## Look first, train second
`python -m hidden_markov_rule_version.diag_hmm --low_dir .../eval15/low --save_dir out_hmm` (no training): prints the structure share, pi, mu and the overlap with the old mask M; panel = R_start | q | old M.

## Run (one seed first; same recipe as phase6 plus the switch)
    python -m hidden_markov_rule_version.train --train_dir .../our485/low --train_high_dir .../our485/high --out_dir runs/hmm_s42 --seed 42 \
      --epochs 30 --lr 3e-3 --lr_schedule cosine --grad_clip 1.0 --target arctan --rec_tol 4.0 --r_smooth split --crop_mode resize --val_count 0 \
      --edge_keep true --out_exposure hold --smooth_gate hmm
    (add `--edge_mask hmm` for option 2)
Score with `python -m hidden_markov_rule_version.eval_official --checkpoint runs/hmm_s42/last.pth --low_dir .../eval15/low --high_dir .../eval15/high --out_exposure hold`.

Pass bar (set before running, same as the coherence gate): against edge-keep + hold seed 42 (20.0997 / 0.7664), keep only if PSNR(RGB) rises >= 0.10 dB and SSIM(RGB) >= 0.005. Only after that, more seeds.

## Status
Checked on synthetic images only (tests: `python -m hidden_markov_rule_version.tests.test_hmm`, 7 tests pass; a 1-epoch CPU run with both switches trains).
Nothing measured on LOL yet. Risk: the coherence gate (a similar idea) failed its pre-set rule.
