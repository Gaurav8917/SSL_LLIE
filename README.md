# SSL_LLIE

Self-supervised low-light image enhancement, built on a replication of S2UNet
(Liu et al., IEEE TIP 2026).

## Where the error actually is

`python tools/diagnose.py budget --low_dir .../low --high_dir .../high`

For a Retinex model whose output keeps the input chromaticity, `R = chroma(I) × T`,
the objective reduces to the choice of the brightness map `T`. Setting
`T = HE(max_c I)` zeroes `L_rec`, `L_Rm` and the colour loss simultaneously, so its
PSNR is the exact optimum of the three dominant loss terms. On LOL eval15:

| brightness target | PSNR |
|---|---|
| `HE(max_c I)` — the paper's prior | 15.58 dB |
| adaptive gamma, output mean only (1 constant) | 16.72 dB |
| **adaptive gamma, mean + spread (2 constants)** — `--brightness adagamma` | **17.85 dB** |

| best per-image gamma (oracle, 1 number/image) | 19.12 dB |
| best per-image tone curve (oracle, 256 numbers/image) | 22.42 dB |
| oracle per-pixel brightness | 22.76 dB |
| oracle brightness + denoised chromaticity | 25.04 dB |

Three consequences:

1. The budget splits **~7.2 dB brightness / ~2.3 dB denoising**. Architecture and
   denoising work competes for the small half.
2. **98.5% of the brightness headroom is a global per-image tone curve.** Spatial
   adaptation is worth 0.34 dB.
3. The right curve is **not inferable from the input**: the oracle exponent
   correlates at most ≈0.5 with any input statistic, while the reference's own mean
   brightness correlates −0.82. Raw PSNR on LOL therefore partly measures how well a
   method's fixed brightness prior matches the dataset's capture conventions.
   `evaluate.py` reports a brightness-invariant `PSNRgain` (best single gain per
   image) alongside it.

This is a ceiling for the *objective*, not for a trained network — a network can
leave the `chroma(I)` family, which is why trained models score above it.

## Flags

| Flag | What it does |
|---|---|
| `--checkerboard` (GAP-M1) | Three-view Neighbor2Neighbor sampling. Views 0/1 are the inputs, view 2 is the target and never enters the network. Adds the N2N regulariser (`--n2n_reg`, default 1.0). |
| `--gamma_views` (GAP-M1b) | Keeps the paper's gamma brightness difference between the two branches *and* a held-out target: observations `v0`, `v1^γ`; targets `v2`, `v2^γ`. Restores `L_l/L_n = v2^(1-γ)`, the extra equation that pins the reflectance/illumination scale. Plain `--checkerboard` drops it and leaves the output scale to the brightness prior alone. |
| `--brightness adagamma` | Per-image gamma brightness target matching `--target_mean` (0.55) and `--target_std` (0.19) instead of `HE(max_c I)`. A plain gamma with the small exponent LOL needs crushes contrast (map std 0.10 vs the references 0.18); the spread rescale fixes that. |
| `--noise_est` (GAP-A2) | Noise estimator trained with a Gaussian NLL on the cross-view residual; bounded inverse-variance weights re-weight the cross-view loss. Training only, needs `--checkerboard`. |
| `--random_crop` | Random native-resolution crops instead of resizing. Resizing correlates neighbouring pixels' noise, which breaks the independence the three-view sampling needs. |
| `--eval_native` | Monitor PSNR/SSIM at native resolution, as `evaluate.py` does. |
| `--colour_weight` | Brightness-weighted chromaticity loss (default 0 = off). |
| `--proposed` | `--checkerboard --gamma_views --noise_est --random_crop --brightness adagamma --colour_weight 0.01`. Explicit flags override. |

No flags = the paper's baseline.

## Quick start (Kaggle)

```python
!git clone https://github.com/Gaurav8917/SSL_LLIE.git
%cd SSL_LLIE
!pip install -q tqdm
!python -m s2unet.selfcheck          # must end with ALL PASS

D = "/kaggle/input/datasets/soumikrakshit/lol-dataset/lol_dataset"

# baseline
!python train.py --train_dir $D/our485/low --eval_low_dir $D/eval15/low \
  --eval_high_dir $D/eval15/high --out_dir /kaggle/working/runs/baseline_s42 \
  --seed 42 --num_workers 2 --random_crop --eval_native

# proposed
!python train.py --train_dir $D/our485/low --eval_low_dir $D/eval15/low \
  --eval_high_dir $D/eval15/high --out_dir /kaggle/working/runs/proposed_s42 \
  --seed 42 --num_workers 2 --proposed --eval_native
```

Every 10 epochs (`--sample_every`) the enhanced test images are written to
`<out_dir>/samples/epoch_XXX/{panel,enhanced}/`.

## Evaluate

```bash
python evaluate.py --checkpoint runs/proposed_s42/last.pth \
  --low_dir $D/eval15/low --high_dir $D/eval15/high --save_dir results/proposed_s42
python tools/diagnose.py ckpt --checkpoint runs/proposed_s42/last.pth
```

Report `last.pth` and the **RGB** columns, mean ± std over several seeds.
`best.pth` is selected on the test images, and the PSNR(Y) column is about 1.3 dB
optimistic (studio-swing luma), so neither should be quoted against the paper.

## Monitoring during training

- `LV_mean / LV_std / LV_floor` — the noise estimator's output. `LV_floor` well above 0
  means it is saturated and the weighting carries no information.
- `NW_keep` — weighted ÷ unweighted reconstruction term. 1.0 is neutral; well below 1
  means the weighting is discarding the pixels the network gets wrong. It was measured
  at 0.44 before the weights were bounded.
- `tools/diagnose.py ckpt` — the learned step sizes. In three-view mode the unrolled
  gradient step descends towards the *input* views while the loss scores against the
  *held-out* view, so the two disagree; a step size collapsing to 0 means the stage has
  switched its unfolding off.

## Notes

- Total loss is negative with `--noise_est` (the NLL has a negative part).
- Training runs at half resolution in three-view mode, testing at full resolution.
- Noise on LOL is correlated between neighbouring pixels (0.2–0.5 measured on dark
  regions), so the three views are only approximately independent.
- The two brightness constants were chosen on LOL eval15. Re-fit them on your own
  training split before quoting numbers, and disclose them as calibrated.
- `lambda1` defaults to the paper's 0.15; earlier experiments on this codebase found
  0.3 better. Pass `--lambda1 0.3`.

## Colour-cast / chroma-noise flags (experimental, off by default)

PSNR hardly sees colour casts and blotchy chroma in dark regions, but panels do.

- `--cast_weight W` : gray-world penalty on the output's channel means (reference-free). Try 1.0.
- `--chroma_tv W`   : TV on output chromaticity, weighted to dark input pixels and away from luminance edges. Try 0.1.

Ablate against the same seed: `--proposed --cast_weight 1.0 --chroma_tv 0.1`. Judge by panels and RGB PSNR.
