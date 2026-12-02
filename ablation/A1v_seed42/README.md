# A1v: per-image gamma on brightness only (seed 42)

Command flag: `--aux adagamma_v` (gamma = clip(0.5 + 0.4*d, 0.5, 0.9), d = mean/median of V; applied to V only,
channel ratios kept). Paper-only code otherwise. LOL our485 for training, eval15 for testing, 256x256, 120 epochs, one run.

| Checkpoint | PSNR (RGB) | SSIM (RGB) |
|---|---|---|
| `last.pth` (epoch 120) | 19.136 | 0.7286 |
| `best.pth` (epoch 110, chosen on the test set) | 19.569 | 0.7419 |
| Paper-only baseline, `last.pth` | 19.466 | 0.8099 |
| Paper-only baseline, `best.pth` (epoch 89) | 19.816 | 0.8103 |

PSNR is 0.25-0.3 dB below the baseline; SSIM is 0.07-0.08 lower and falls during training (0.788 at epoch 40).
Output colours and brightness match the reference better, but noise in dark regions is amplified (visible grain).
The earlier per-channel `adagamma` looked washed out at epoch 30 and was stopped.

Code that produced this run: `code/` (repo commit 222eea3, folder ablation/).
Run with: python train.py ... --seed 42 --aux adagamma_v
