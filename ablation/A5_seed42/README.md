# A5: pixel-wise curve head in R-Prox + global-context gate in L-Prox (seed 42)

Command flags: `--curve_iters 3 --global_lprox`. 155,911 parameters (baseline 148,684). LOL our485 for training,
eval15 for testing, 256x256, 120 epochs, one run.

| Checkpoint | PSNR (RGB) | SSIM (RGB) |
|---|---|---|
| `best.pth` (epoch 60, chosen on the test set) | 19.715 | 0.8203 |
| `last.pth` (epoch 120) | 17.994 | 0.8038 |
| mean of last 10 epochs | 18.02 | 0.8029 |
| Baseline seed 42: `best` / `last` / last-10 mean | 19.816 / 19.466 / 19.08 | 0.8103 / 0.8099 / 0.8044 |
| Baseline seed 43: `best` / `last` / last-10 mean | 19.573 / 19.020 / 18.84 | 0.8083 / 0.8053 / 0.7993 |

PSNR peaks at epoch 60 (19.715) and then falls to about 18.0 by epoch 120, while the training loss keeps decreasing.
Epoch-to-epoch spread in the last 40 epochs is small (std 0.17 dB; baseline 0.49-0.61 dB).
At the end of training PSNR is about 0.8-1.0 dB below the baselines' last-10 mean; SSIM is level with them.
Best-checkpoint PSNR is inside the baseline seed range.

Code that produced this run: `code/` (repo commit 51780e3, folder ablation/).
Run with: python train.py ... --seed 42 --curve_iters 3 --global_lprox
