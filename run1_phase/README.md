# run1_phase: cleaned input + exposure-stable target

`fixing_model_phase` with three changes. Same U-Net (128,872 parameters), same five losses, same exposure hold. Strictly reference-free training.

| # | Change | File | Why |
|---|---|---|---|
| 1 | Wavelet cleaning of the dark input I at native size -> J (2-level Haar, 4 shifts, soft threshold 1.5 x noise level, detail bands only) | `clean.py` | removes noise before brightening makes it larger; the low band (regional brightness) is untouched |
| 2 | Target `F = (2/pi) atan(c (L_s + 1/255) / G)`, G = geometric mean of (L_s + 1/255) of the image | `prep.py`, `target.py` | a darker photo of the same scene gets nearly the same target. c is set once from the training low images so that the mean F equals that of the old formula |
| 3 | Start learning rate 1e-3 (was 3e-3) | `train.py` | the baseline collapsed once at 3e-3 (epochs 13-15); not tested alone on LOL |

The five losses see J instead of I. w4 and w5 are recalculated by the same rules, so their values change.

## Train (Kaggle, one cell)
```python
import os
if not os.path.exists("/kaggle/working/SSL_LLIE"):
    !git clone -q https://github.com/Gaurav8917/SSL_LLIE.git /kaggle/working/SSL_LLIE
%cd /kaggle/working/SSL_LLIE
!git pull -q
LOL = "/kaggle/input/datasets/soumikrakshit/lol-dataset/lol_dataset"
!python -m run1_phase.train --lol_dir {LOL} --out_dir /kaggle/working/run1_out
```
Inference: `python -m run1_phase.inference --checkpoint <run>/best_eval15.pth --input_dir <low> --output_dir <out> [--high_dir <references>]`
(keep `config.json` next to the checkpoint: it holds c). Test on CPU: `python -m run1_phase.smoke_test`.

## What is measured, what is not
eval15, native size, RGB, 8-bit, torchmetrics:

| | PSNR | SSIM |
|---|---|---|
| fixing_model_phase, best epoch 107 / last epoch 120 | 20.0230 / 20.0173 | 0.7483 / 0.7479 |
| the same trained weights + changes 1 and 2, **no retraining** (c = 1.274) | 20.216 | 0.781 |
| S2UNet, authors' weights | 20.4270 | 0.7875 |

**Not measured yet:** training with these changes. The c = 1.274 came from 6 training images; `train.py` sets it from all 485.
Gate: PSNR >= +0.10 dB and SSIM >= +0.005 over the baseline (best with best, last with last), and not below 20.216 / 0.781.

## To disclose in the paper
eval15 was used to compare these settings and is shown during training; `best_eval15.pth` is selected on it, so report the last epoch next to it.
Credits: wavelet soft thresholding (Donoho), cycle spinning (Coifman and Donoho), log-average brightness (Reinhard et al.), atan curve (Singh and Bhandari 2025), noise estimate (Immerkaer).

## Diagnostic switch: `--train_on_raw`
Trains on the original dark images (no wavelet cleaning); testing still cleans. The target F and c are unchanged.
Purpose: to check whether cleaning during training is why the network learns less colour correction. Not a result yet.

    python -m run1_phase.train --lol_dir <LOL root> --out_dir <output folder> --lr 3e-3 --train_on_raw
