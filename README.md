# SSL_LLIE

Self-supervised low-light image enhancement, built on a replication of S2UNet
(Liu et al., IEEE TIP 2026) with experimental additions.

## Additions to the S2UNet baseline

| Flag | What it does |
|---|---|
| `--checkerboard` (GAP-M1) | Three-view Neighbor2Neighbor sampling instead of gamma + Poisson. Views 0/1 are the inputs, view 2 is the target and never enters a data-fidelity step. Adds the N2N regulariser (`--n2n_reg`, default 1.0). |
| `--noise_est` (GAP-A2) | Noise estimator trained with a Gaussian NLL on the cross-view residual; its inverse-variance weights re-weight the cross-view loss (`--noise_weight`, default 0.5). Training only, needs `--checkerboard`. |
| `--colour_weight` | Brightness-weighted chromaticity loss (default 0 = off). |
| `--random_crop` | Train on random native-resolution crops instead of resizing. Resizing correlates the noise of neighbouring pixels, which breaks the independence the three-view sampling needs. Recommended with `--checkerboard`. |
| `--eval_native` | Monitor PSNR/SSIM at native resolution (as `evaluate.py` does). |
| `--proposed` | Shortcut for `--checkerboard --noise_est --colour_weight 0.01`. |

No flags = the paper's baseline.

## Quick start (Kaggle)

```python
!git clone https://github.com/Gaurav8917/SSL_LLIE.git
%cd SSL_LLIE
!pip install -q tqdm
!python -m s2unet.selfcheck          # should end with ALL PASS

D = "/kaggle/input/datasets/soumikrakshit/lol-dataset/lol_dataset"

# baseline
!python train.py --train_dir $D/our485/low --eval_low_dir $D/eval15/low \
  --eval_high_dir $D/eval15/high --out_dir /kaggle/working/runs/baseline_s42 \
  --seed 42 --num_workers 2

# proposed model
!python train.py --train_dir $D/our485/low --eval_low_dir $D/eval15/low \
  --eval_high_dir $D/eval15/high --out_dir /kaggle/working/runs/proposed_s42 \
  --seed 42 --num_workers 2 --proposed
```

Every 10 epochs (`--sample_every`) the enhanced test images are written to
`<out_dir>/samples/epoch_XXX/{panel,enhanced}/`.

## Evaluate (native resolution, RGB metrics)

```bash
python evaluate.py --checkpoint runs/proposed_s42/last.pth \
  --low_dir $D/eval15/low --high_dir $D/eval15/high --save_dir results/proposed_s42
```

Report `last.pth`, the **RGB** columns, mean ± std over several seeds.
`best.pth` is selected on the test images and the PSNR(Y) column is about 1.3 dB
optimistic (studio-swing luma), so neither should be quoted against the paper.

## Notes

- The total loss is negative when `--noise_est` is on (the NLL has a negative part).
- Training runs at half resolution in three-view mode, testing at full resolution.
- Noise on LOL is mildly correlated between neighbouring pixels, so the views are
  only approximately independent.
