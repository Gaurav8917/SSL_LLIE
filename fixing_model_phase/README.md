# fixing_model_phase

Self-contained training code of the current best model: Phase 6 start state + small U-Net + five reference-free losses (L1 to L5) + exposure hold at the output.
It does not import anything from `basepaper/`, `phase5/` or `phase6/`. Its numbers were checked to be identical to the `phase6/` code (loss, gradients, output; difference 0.0).

| file | job |
|---|---|
| `config.py` | all settings (128,872-parameter model, loss constants) |
| `prep.py` | start state: L0, noise estimate, L_s, F, R0, R_start, L_start |
| `model.py` | U-Net, enhanced image R, exposure hold |
| `losses.py` | L1 to L5 and their weighted sum |
| `balance.py` | sets w4 and w5 once from training images, then fixed |
| `data.py` | reads only the low-light training images |
| `monitor.py` | display-only eval15 numbers and the 493.png comparison panel |
| `train.py` | training loop |
| `metrics_noref.py` | no-reference metrics of S2UNet Table V: NIQE, PI, BRISQUE, LOE (lower is better) |
| `s2unet_png.py` | runs the authors' released S2UNet weights (from a clone of their repo) and saves lossless PNG, for a fair comparison |
| `inference.py` | enhance any folder of images with a checkpoint (optional scoring) |
| `weights/` | trained checkpoint, `config.json` and log |
| `metrics_noref.py` | no-reference metrics of S2UNet Table V: NIQE, PI, BRISQUE, LOE (lower is better) |
| `inference.py` | enhance any folder (any dataset); prints PSNR / SSIM if references are given |
| `export_weights.py` | pack a finished run into a small weights-only folder under `weights/` |

Run (from the repo root): `python -m fixing_model_phase.train --lol_dir <LOL root> --out_dir <output folder>` (120 epochs by default, no seed).

Outputs in `--out_dir`: `last.pth` (final epoch, nothing selected), `best_eval15.pth` (epoch with the highest eval15 PSNR; selected using the reference, so optimistic), `epoch_010.pth` ... every 10 epochs, `train_log.txt`, `config.json`, and `panels/` (`panel_progress.png` = input, R_start, reference and the output of every 10th epoch for 493.png; `493_epoch_XXX.png` = the 8-bit output itself).

Score a checkpoint (`best_eval15.pth` or `last.pth`) in the authors' protocol: `python -m phase6.eval_official --checkpoint <out_dir>/best_eval15.pth --low_dir <LOL>/eval15/low --high_dir <LOL>/eval15/high --save_dir <folder>`.

Disclosure: eval15 is shown during training (numbers and panel). `best_eval15.pth` is selected on eval15 PSNR; `last.pth` is not selected on anything.

Other datasets: `python -m fixing_model_phase.inference --checkpoint fixing_model_phase/weights/<run>/best_eval15.pth --low_dir <images> --save_dir <out> [--high_dir <references>]` (native size, 8-bit PNG output like the authors' test.py).

Inference on any dataset (native resolution, 8-bit output, optional scoring):
`python -m fixing_model_phase.inference --checkpoint fixing_model_phase/weights/best_eval15.pth --input_dir <low images> --output_dir <out> [--high_dir <references>]`
The checkpoint is loaded weights-only, and `config.json` next to it is read for the settings.

No-reference metrics for the unpaired sets (LIME, MEF, NPE, DICM, VV): `pip install pyiqa` (needs internet on first use), then
`python -m fixing_model_phase.metrics_noref --enhanced_dir <enhanced images> --input_dir <original low-light images> --csv scores.csv`
NIQE, PI and BRISQUE come from pyiqa (the same calls as `evaluate.py` of the S2UNet repo). LOE (default `--loe_mode authors`) reproduces `eval_loe.py` of the S2UNet repo exactly (checked: identical values on random images); `--loe_mode paper` follows Wang et al. 2013 (down-sampling by 50 / min(H, W)).
Compare methods only with numbers scored by this same code (run the other methods' outputs through it), not with numbers printed in papers.
