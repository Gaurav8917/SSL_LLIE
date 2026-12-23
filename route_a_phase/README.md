# route_a_phase

`fixing_model_phase` with a new **start state (Route A)**. Everything else (U-Net, five losses, exposure hold, training loop, monitor, inference) is the same code.
Self-contained: imports nothing from `basepaper/`, `phase5/`, `phase6/` or `fixing_model_phase/`. Use the no-reference metric tool and the S2UNet runner from `fixing_model_phase/` (they only read image folders).

## What changed against `fixing_model_phase`

| # | change | file | why |
|---|---|---|---|
| 1 | Reflectance `R = I / L_s` (smooth bilateral illumination) instead of `I / L0` (raw max-RGB). `R_start = clamp(R * F)`, `L_start = clamp(L_s / F)`. | `prep.py` | Dividing by the raw `L0` removes all brightness texture, so it ended up in `L_start` and was lost. Now the texture stays in R and `L_start` is smooth. |
| 2 | Pure black pixels (`L0 < 1e-4`, 4.35 % on one eval15 image) get the colour of their neighbours (Gaussian, sigma 2). | `prep.py` | `R` is 0 there: black specks that added false detail (hp 0.0466 -> 0.0384 on that image). |
| 3 | L2 anchor compares `blur(max_c R)` (9x9 mean) with `F`, not `max_c R` with `F`. `anchor_blur = 9` in `config.py` (0 = old L2). | `losses.py`, `config.py` | `max_c R_start` is no longer `F`. The old L2 would pull the texture back to the smooth `F`: its value at the start state was 0.047 against 0.0096 with the blur (synthetic test). |
| 4 | Noise band of L4 and L5 uses the real gain `F / L_s` (was `F / L0`). | `losses.py` | The brightening gain is now `F / L_s`. |

`w4` and `w5` are set by the same balance rule from the new start state, so their values will differ from the old run (they are printed at the start of training and saved in `config.json`).
Changes 3 and 4 are adaptations needed by change 1, not separate ideas. A run of this folder therefore tests the start state **together with** these two adaptations.

Checks done (synthetic images, CPU): the start state equals an independent numpy version of `matlab_start_state/route_a_start.m` (max difference 5e-7); `R_start * L_start = I` (error 3e-9); black pixels are filled; training for 2 epochs, the panel and `inference.py` run. No training on real LOL data has been done yet.

## Train (Kaggle, one cell, 120 epochs, no seed)

```python
import os, sys
if not os.path.exists("/kaggle/working/SSL_LLIE"):
    !git clone -q https://github.com/Gaurav8917/SSL_LLIE.git /kaggle/working/SSL_LLIE
%cd /kaggle/working/SSL_LLIE
!git pull -q
LOL = "/kaggle/input/datasets/soumikrakshit/lol-dataset/lol_dataset"
from route_a_phase.train import main            # run in the notebook so the panel is displayed
sys.argv = ["train", "--lol_dir", LOL, "--out_dir", "/kaggle/working/route_a_run", "--epochs", "120"]
main()
```

If `route_a_phase` was imported before the `git pull` in the same session, restart the kernel first.

Outputs are the same as in `fixing_model_phase`: `last.pth`, `best_eval15.pth` (selected on eval15 PSNR with the reference, optimistic), `epoch_XXX.pth`, `train_log.txt`, `config.json`, `panels/`.

## Compare with the baseline (same protocol)

| run | PSNR | SSIM |
|---|---|---|
| `fixing_model_phase`, best epoch 107 | 20.0230 | 0.7483 |
| `fixing_model_phase`, last epoch 120 | 20.0173 | 0.7479 |
| S2UNet released weights | 20.4270 | 0.7875 |

Gate: keep only if PSNR >= +0.10 dB and SSIM >= +0.005 over the baseline (best vs best and last vs last). One run first. There is no seed, so a run that only just clears the gate must be repeated.

## Inference and scoring

```
python -m route_a_phase.inference --checkpoint <run>/best_eval15.pth --input_dir <low images> --output_dir <out> [--high_dir <references>] [--keep_format]
python -m fixing_model_phase.metrics_noref --enhanced_dir <out> --input_dir <low images>
```

## Open points (not tested)

- Training images are resized to 256 x 256, testing is at native size. The filter sizes (bilateral radius 4, fill sigma 2) are in pixels, so at native size they cover a smaller part of the scene. This was already true before.
- The start state keeps the noise in R (4.2x the reference noise level on one image, measured in MATLAB). Whether L4 removes it without removing the texture is what this run tests.
