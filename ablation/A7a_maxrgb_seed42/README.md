# A7a: analytic initial illumination L0 = max(R, G, B) (seed 42)

Command flag: `--analytic_L maxrgb` (confirmed in `config.json`). 139,403 parameters (baseline 148,684; 9,281 fewer, the learned
illumination head is not built). LOL our485 for training, eval15 for testing, 256x256, 120 epochs, one run.
Only `best.pth`, `config.json` and `train_log.txt` are kept; `last.pth` was not saved to the repo.

| Checkpoint | PSNR (RGB) | SSIM (RGB) |
|---|---|---|
| `best.pth` (epoch 84, chosen on the test set) | 19.693 | 0.8094 |
| last epoch (120) | 18.671 | 0.8027 |
| mean of last 10 epochs | 19.038 | 0.8070 |
| Baseline seed 42: `best` / `last` / last-10 mean | 19.816 / 19.466 / 19.08 | 0.8103 / 0.8099 / 0.8044 |
| Baseline seed 43: `best` / `last` / last-10 mean | 19.573 / 19.020 / 18.84 | 0.8083 / 0.8053 / 0.7993 |

The last-10 mean PSNR (19.038) lies between the two baseline seeds (18.84 and 19.08); the last-10 mean SSIM (0.8070) is 0.0026 above
baseline seed 42 and 0.0077 above seed 43, while the two baselines differ from each other by 0.0051. This is one seed, so it shows
about equal quality with fewer parameters, not an improvement.
PSNR in the last 10 epochs ranges from 18.63 to 19.65 dB (last-40 std 0.39).
No-reference metrics on LIME / VV / NPE and a visual check of over-exposure and noise: not yet run for this checkpoint.

`train_log.txt` has 122 epoch lines for 120 epochs: epochs 1 and 2 appear twice, from a first start that was stopped after two epochs
and a second start from epoch 1 in the same folder. Epochs 3-120 occur once; the numbers above use the last line of each epoch.

Code that produced this run: `code/` (repo commit 834ed4a, folder ablation/).
Run with: python train.py ... --seed 42 --analytic_L maxrgb
