# A6: Multinex prior maps as extra inputs of R-Prox and L-Prox (seed 42)

Command flag: `--priors`. 150,220 parameters (baseline 148,684; +1,536). LOL our485 for training,
eval15 for testing, 256x256, 120 epochs, one run. `last.pth` was not saved to the repo for this run.

| Checkpoint | PSNR (RGB) | SSIM (RGB) |
|---|---|---|
| `best.pth` (epoch 113, chosen on the test set) | 19.287 | 0.7979 |
| last epoch (120) | 16.794 | 0.7798 |
| mean of last 10 epochs | 18.185 | 0.7915 |
| Baseline seed 42: `best` / `last` / last-10 mean | 19.816 / 19.466 / 19.08 | 0.8103 / 0.8099 / 0.8044 |
| Baseline seed 43: `best` / `last` / last-10 mean | 19.573 / 19.020 / 18.84 | 0.8083 / 0.8053 / 0.7993 |
| A5: `best` / last-10 mean | 19.715 / 18.02 | 0.8203 / 0.8029 |

The last-10 mean is 0.65 to 0.9 dB (PSNR) and 0.009 to 0.013 (SSIM) below the two baselines. The baselines'
last-10 means differ from each other by 0.24 dB, so the gap is larger than that seed difference, but this is one seed.
PSNR in the last 10 epochs ranges from 16.8 to 19.3 dB (last-40 std 0.70; baseline 0.49-0.61), so `best.pth` is a favourable epoch.
No-reference metrics on LIME / VV / NPE: not yet run for this checkpoint.

Code that produced this run: `code/` (repo commit 808ff91, folder ablation/).
Run with: python train.py ... --seed 42 --priors
