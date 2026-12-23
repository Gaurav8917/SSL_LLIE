# nsr_net_reading: notes on the NSR-NET code (reading notes, not our code)

Source read: https://github.com/ggl-sourse/nsr-net (commit 0d794ba, 23 Mar 2026, author name shown by git: `ggl_code`).
This folder holds only **our notes in our own words**. No code of that repository is copied here, because the repository has **no licence file** (so, by default, the authors keep all rights). Read the original code at the link above.

## Which paper is it?

Most likely **NSR-NET** (Gao et al., Signal, Image and Video Processing, 2026), the paper we read earlier. This is a match by content, not something the repository says: it has no README and no paper link.
Evidence that matches:
- Start state `(I + 0.003) / (max-RGB + eps)`: the "NSRI" start of the paper.
- A small denoiser trained with a pair-downsampling (ZS-N2N style) loss: the "RDM" part.
- Cubic brightening curves `x + a * x * (x - 1) * (x - 0.6) * 25/6` with `0.6` as the middle point: the "IOM" part.
- The result file `LOL_ALLTEST_result/psnr_ssim_time.xlsx` in the repository has mean **PSNR 19.6556, SSIM 0.7808** over 15 LOL test images (we read that file; we did not re-run anything). This agrees with the paper's LOL numbers (19.66 / 0.78) as we noted them.

Two things that do NOT match or are unclear:
- Parameter count by hand from the code: Dnoise 57,283 + corrector 43,782 = **101,065** (counted by hand, the code was not run). The paper says 91,535. The difference is unexplained.
- A log in the repository shows the folder name `IOUNet-Iterative-optimization-of-unsupervised-low-light-enhancement`, so the project may have had an earlier name (hypothesis).

## What the repository contains

| file | what it is |
|---|---|
| `enhance_net.py` | The model: start decomposition, denoiser `Dnoise`, brightening network `ill_corrector`, and the training loss call. |
| `loss.py` | All loss terms (below). |
| `utils.py` | Helpers: `pair_downsampler` (the two sub-images), image loading and saving, Sobel and Laplacian helpers (most are used only by `main.py`). |
| `train.py` | Training on a folder (LOL train_low, 485 images). |
| `train_single.py` | Trains a fresh model separately on every test image (zero-shot style) and scores it. As uploaded it cannot run: the lines that define `--train_path`, `--save` and `--ref_path` are commented out. |
| `test.py` | Runs a saved weight file on a folder and computes PSNR and SSIM. Default weights `model/LOL/weights_1000.pt`. |
| `main.py` | Imports `Retinex_decompose`, an iterative optimisation (alpha, beta, lambdas, rho): leftover of the older project. **That module is not in the repository.** |
| `model/LOL/weights_*.pt` | 21 saved weights, epochs 0 to 1000. Not opened by us: `.pt` files can hold arbitrary code. |
| `LOL_ALLTEST_result/`, `LSRW_*_test_result/` | Their output images and a results table. |
| `.idea`, `__pycache__`, `updata.bat` | Editor, cache and a git-history script. Not relevant. |

Missing from the repository, so it cannot run as it is: `Retinex_decompose.py`, `PSNR_SSIM.py` (both imported), and the datasets.

## The pipeline (from `enhance_net.py`)

1. **L** = max over R, G, B of the input. **eps** = mean of the input, limited to [0.03, 0.06], per image.
2. **R_in** = (input + 0.003) / (L + eps). No smoothing of L at all, so texture and noise stay in R_in. (Our Route A smooths L first.)
3. **Two sub-images** from R_in: average of the two anti-diagonal pixels of every 2x2 block, and average of the two main-diagonal pixels. Half size each.
4. **Denoiser** (4 conv layers, 3 to 64 to 64 to 32 to 3 channels) predicts the noise; the cleaned image is `R - denoiser(R)`. It is applied to both sub-images and to the full R_in, giving **R_clear** (clamped to [1e-4, 1]).
5. **Brightening network** (6 conv layers, input = L and R_clear, 4 channels, with one skip by concatenation). It outputs 6 maps `a1..a6` (sigmoid, one per pixel). R_clear goes through the cubic curve 6 times, each time with its own map; after each step values are clamped to [0.001, 0.999] and the final result to [0.01, 0.99].
6. The **output** is this result image directly (not R times L).

## The losses (from `loss.py`; weights as in the code)

- **Noise term (x160 on the first two groups):** the denoised sub-image 1 must match sub-image 2 (and the reverse), `MSE(R_1, den(R_2)) + MSE(R_2, den(R_1))`. Then the denoised sub-images must match the sub-images of R_clear. Plus 5 x squared-gradient smoothness of the result.
- **Smoothness of R_clear:** 5 x mean squared gradient.
- **Structure:** 100 x MSE(R_clear, result) + 10 x a 4-direction gradient comparison on 4x4-pooled grey images.
- **Brightness:** 5 x match of the local (5x5) variance of L with that of the max channel of the result; 5 x the mean of 3x3 patches of the result must equal the constant **0.6**.
- **Colour:** 3 x angle between the RGB vectors of R_clear and result; 30 x KL divergence between the softmax over channels of the input and of the result.

Training settings in `train.py`: Adam, lr 1e-4, weight decay 3e-4, batch 8, 1001 epochs, gradient clip 5, no shuffling, full-size images, checkpoint and test-image outputs every 50 epochs.

## Points to keep in mind when we compare with our model

- The exposure target 0.6 is a fixed constant tied to the data. In our paper it would be a reference-informed constant and has to be disclosed.
- Their sub-image split is the diagonal-average one. We measured noise correlation 0.34 between our two sampled pixels on one image. The same independence question applies there (not tested on their data).
- Their start (unsmoothed L) is the closest relative of our Route A. Differences: they denoise inside the network with the pair-downsampling loss, and the output is a curve-adjusted image.
- The test script, the checkpoint choice and the training schedule (1001 epochs, checkpoint 1000 used for the result) are theirs; we did not re-run any of it.
