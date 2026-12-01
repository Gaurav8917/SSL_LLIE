# basepaper: S2UNet as in the paper

Liu et al., "Self-Supervised Unfolding Network With Shared Reflectance Learning
for Low-Light Image Enhancement", IEEE TIP 35, 2026, pp. 800-815.

This folder is the paper's method only. None of this repo's additions are here
(no three-view sampling, noise estimator, N2N regulariser, colour loss or exposure loss).

## What follows the paper
- Auxiliary image I_n = I_l^0.8, Poisson noise with s = 1000 on both images (Alg. 1).
- ID module (shared weights), 3 unfolding stages, R-Prox with channel and spatial attention,
  L-Prox with two 5x5 residual blocks.
- Losses: L_id = L_ir + L_con + L_iie; L_uf = L_rec + L_R + L_s + mu*L_il, stage weights 0.3 / 1.
- lambda1 0.15, lambda2 0.05, lambda3 0.1, theta 0.1, mu 0.01; AdamW, fixed lr 0.001,
  120 epochs, batch 16, images resized to 256x256, no augmentation.
- Parameters: 148,684 (paper Table VI: 0.1487 M).

Values the paper does not state (e.g. attention reduction ratio 4) are marked "NOT IN PAPER" in `config.py`.

## Run (Kaggle or local)
```
python train.py --train_dir $D/our485/low --eval_low_dir $D/eval15/low \
    --eval_high_dir $D/eval15/high --out_dir runs/basepaper --seed 42
python evaluate.py --help
```

## Metrics
The paper does not say whether PSNR is computed on RGB or on Y. `evaluate.py` and the training
log print both, so say which one you quote. Report from `last.pth`, not `best.pth`
(best is chosen on the test set).
