# A3: meangamma target, goal 0.5 (seed 42)

Command flags: `--target meangamma --target_mean 0.5`. Paper-only code otherwise.

| Checkpoint | PSNR (RGB) | SSIM (RGB) |
|---|---|---|
| `last.pth` (epoch 120) | 16.307 | 0.7892 |
| `best.pth` (epoch 99, chosen on the test set) | 16.639 | 0.7976 |
| Goal 0.4 run, `last.pth` | 16.194 | 0.7883 |
| Paper-only baseline, seed 42 `last.pth` | 19.466 | 0.8099 |

Raising the goal from 0.4 to 0.5 changed PSNR by about 0.1 dB, so brightness level is not the cause. L_Rm is small (0.007):
the network reproduces the target, and a global gamma curve (no contrast stretch) caps PSNR well below the paper's HE target.

Code that produced this run: `code/` (repo commit 76ef53b, folder ablation/).
