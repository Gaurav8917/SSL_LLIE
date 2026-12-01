# M1b: three-view sampling + the paper's gamma pair (seed 42)

Command flags: `--checkerboard --gamma_views`. LOL our485 for training, eval15 for testing,
256x256, 120 epochs, one run.

| Checkpoint | PSNR (RGB) | SSIM (RGB) |
|---|---|---|
| `last.pth` (epoch 120) | 18.689 | 0.7998 |
| `best.pth` (epoch 112, chosen on the test set) | 19.248 | 0.8168 |
| Paper-only baseline, `last.pth` | 19.466 | 0.8099 |
| Paper-only baseline, `best.pth` (epoch 89) | 19.816 | 0.8103 |

No PSNR gain over the baseline for this seed. Epoch-to-epoch variation is larger than the baseline's.
Epoch time 22.6 s against 48.9 s for the baseline.

Code that produced this run: `code/` (repo commit 511f3a6, folder ablation/).
Run with: python train.py ... --seed 42 --checkerboard --gamma_views
