# A3 (first attempt): meangamma target, goal 0.4 (seed 42)

Command flags: `--target meangamma` (`--target_mean` not yet existing, value 0.4). Paper-only code otherwise.
Target of the maximum-entropy term in Eq. (15) is V ** g with g set per image so the mean is about 0.4 (about 0.37 in practice).

| Checkpoint | PSNR (RGB) | SSIM (RGB) |
|---|---|---|
| `last.pth` (epoch 120) | 16.194 | 0.7883 |
| `best.pth` (epoch 111, chosen on the test set) | 16.468 | 0.7939 |
| Paper-only baseline, seed 42 `last.pth` | 19.466 | 0.8099 |
| Paper-only baseline, seed 43 `last.pth` | 19.020 | 0.8053 |

PSNR is about 3 dB below the baseline while SSIM is only about 0.02 lower: the output is clean but too dark.
The goal 0.4 was too low for a max-RGB target (the mean max-RGB of a histogram-equalised image is 0.5, of LOL our485 high images 0.5).
Follow-up run with goal 0.5: `A3_meangamma05_seed42`.

Code that produced this run: `code/` (repo commit 76ef53b, folder ablation/); run with `--target meangamma` (default `--target_mean 0.4`).
