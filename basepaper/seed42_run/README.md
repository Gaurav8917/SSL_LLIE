# S2UNet (paper-only code) trained on LOL our485, seed 42, 120 epochs

Evaluated on LOL eval15, images resized to 256x256, one run.

| Checkpoint | PSNR (RGB) | SSIM (RGB) |
|---|---|---|
| epoch 120 (`last.pth`, not uploaded) | 19.466 | 0.8099 |
| epoch 89 (`best.pth`) | 19.816 | 0.8103 |

Paper (LOL): 20.43 / 0.788.

`best.pth` was picked on the test set (eval15), so quote the epoch-120 numbers
when comparing. Files: `best.pth`, `config.json`, `train_log.txt`.

Code that produced this run: `code/` (repo commit bb13a94, folder basepaper/).
Run with: python train.py ... --seed 42 (no extra flags).
