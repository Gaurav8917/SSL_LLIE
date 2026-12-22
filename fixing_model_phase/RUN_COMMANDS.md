# Run commands (Kaggle cells)

Copy each block into its own Kaggle cell. Replace the `<...>` placeholders
(no angle brackets left in the final command).

Rules that keep the numbers honest:
- Use a **fresh output folder** every run (the `rm -rf` line does this). An old
  folder with leftover images gives wrong means or a "no input image named ..." error.
- **Saved image format changes the scores** (JPEG vs PNG). Use the same saving
  method for both models when you compare them.
- Lower is better for NIQE, PI, BRISQUE, LOE. Higher is better for PSNR, SSIM.
- Our checkpoint `best_eval15.pth` was picked using the LOL eval15 reference
  images. Mention this in the paper.

---

## 0. Setup (run once per Kaggle session)

```python
import os
# Clone our repo only if it is not already there.
if not os.path.exists("/kaggle/working/SSL_LLIE"):
    !git clone -q https://github.com/Gaurav8917/SSL_LLIE.git /kaggle/working/SSL_LLIE
%cd /kaggle/working/SSL_LLIE
!git pull -q                      # get the latest code
!pip install -q pyiqa             # needed only for NIQE / PI / BRISQUE
```

---

## 1. Our model, WITH reference images (PSNR / SSIM)

Use for paired sets (LOL, LOL-v2, LSRW ...). Low and high images must
match one to one (same names, or the same sorted order).

```python
LOW  = "<folder with low-light images>"
HIGH = "<folder with reference (normal-light) images>"

!rm -rf /kaggle/working/ours_paired
# Enhances every image at its native size, saves 8-bit PNG,
# and prints PSNR / SSIM against HIGH (same protocol as S2UNet authors).
!python -m fixing_model_phase.inference \
    --checkpoint fixing_model_phase/weights/best_eval15.pth \
    --input_dir  $LOW \
    --high_dir   $HIGH \
    --output_dir /kaggle/working/ours_paired
```

---

## 2. Our model, WITHOUT reference images (NIQE / PI / BRISQUE / LOE)

Use for unpaired sets (LIME, MEF, NPE, DICM, VV ...).
`--keep_format` saves each output with the SAME file name and extension as its
input (JPG stays JPG). This is what the S2UNet authors' `test.py` does, so it
is the fair choice when comparing with Table V.

```python
LOW = "<folder with low-light images>"

!rm -rf /kaggle/working/ours_out
# Step 1: enhance and save (authors' saving style).
!python -m fixing_model_phase.inference \
    --checkpoint fixing_model_phase/weights/best_eval15.pth \
    --input_dir  $LOW \
    --output_dir /kaggle/working/ours_out \
    --keep_format

# Step 2: score. --input_dir is needed because LOE compares output with the dark input.
!python -m fixing_model_phase.metrics_noref \
    --enhanced_dir /kaggle/working/ours_out \
    --input_dir    $LOW \
    --csv          /kaggle/working/ours_out_scores.csv    # optional: per-image scores
```

Optional: lossless PNG output instead (drop `--keep_format`). Scores will differ
from the JPEG-style run, so never mix the two when comparing models.

---

## 3. S2UNet released weights, WITHOUT reference (re-verify Table V)

Runs the authors' own `test.py` and their own saving, then scores with our
metric code (checked equal to the authors' scripts on 10 LIME images).

```python
import os
LOW = "<folder with low-light images>"

# Get the authors' code + weights (read-only copy of J-Liu-DL/S2UNet).
if not os.path.exists("/kaggle/working/S2UNet_authors"):
    !git clone -q https://github.com/J-Liu-DL/S2UNet.git /kaggle/working/S2UNet_authors

!rm -rf /kaggle/working/s2_out
%cd /kaggle/working/S2UNet_authors
# Authors' test script: saves outputs under the input's own file name.
!python test.py --test_lowlight_dir $LOW \
    --model_path ./checkpoints/new_model_weights.pth \
    --save_dir /kaggle/working/s2_out

%cd /kaggle/working/SSL_LLIE
!python -m fixing_model_phase.metrics_noref \
    --enhanced_dir /kaggle/working/s2_out \
    --input_dir    $LOW
```

Table V datasets and image counts in the paper: LIME 10, MEF 17, NPE 8,
DICM 69, VV 24. If your folder has a different count, the mean will not be
comparable with the table.

Our check on VV (24 images): authors' weights gave BRISQUE 21.61, the paper
text says 21.57.

---

## 4. S2UNet released weights, WITH reference (PSNR / SSIM)

Lossless PNG output from the authors' network (same pixels as their `test.py`
on PNG inputs), then the authors' own `evaluate.py` with a GT folder.
Note: this PSNR/SSIM route was not run by us on Kaggle yet.

```python
LOW  = "<folder with low-light images>"
HIGH = "<folder with reference images>"

!rm -rf /kaggle/working/s2_paired
!python -m fixing_model_phase.s2unet_png \
    --s2unet_dir /kaggle/working/S2UNet_authors \
    --input_dir  $LOW \
    --output_dir /kaggle/working/s2_paired

%cd /kaggle/working/S2UNet_authors
# Needs the same file names in the output folder and HIGH.
!python evaluate.py --test_dir /kaggle/working/s2_paired --test_gt_dir $HIGH
%cd /kaggle/working/SSL_LLIE
```

---

## What each script does

| File | Purpose |
|---|---|
| `inference.py` | Run our model on a folder. `--high_dir` adds PSNR/SSIM, `--keep_format` copies authors' saving. |
| `metrics_noref.py` | NIQE, PI, BRISQUE (pyiqa) and LOE (authors' version by default). |
| `s2unet_png.py` | Run the authors' S2UNet weights, save lossless PNG. |
| `weights/best_eval15.pth` | Our model, epoch 107 (LOL eval15 PSNR 20.0230, SSIM 0.7483). |
| `weights/last.pth` | Our model, epoch 120 (20.0173 / 0.7479). |
| `weights/config.json` | Settings read by `inference.py`. Keep it next to the checkpoint. |
