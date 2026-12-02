# Paper-only baseline, seed 43

Same code and settings as `seed42_run`, only `--seed 43`. LOL our485 for training, eval15 for testing, 256x256, 120 epochs.

| Checkpoint | PSNR (RGB) | SSIM (RGB) |
|---|---|---|
| `last.pth` (epoch 120) | 19.020 | 0.8053 |
| `best.pth` (epoch 112, chosen on the test set) | 19.573 | 0.8083 |
| Seed 42, `last.pth` | 19.466 | 0.8099 |
| Seed 42, `best.pth` (epoch 89) | 19.816 | 0.8103 |

Seed-to-seed spread of the baseline: 0.25-0.45 dB PSNR, 0.002-0.005 SSIM. Ablation differences smaller than this are not
distinguishable from the seed.

Code that produced this run: `code/` (repo commit bb13a94, folder basepaper/).
Run with: python train.py ... --seed 43
