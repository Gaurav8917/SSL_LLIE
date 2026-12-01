# ablation: paper code + one change at a time

Copy of `basepaper/` with ablation switches. All defaults equal the paper, so
running without flags reproduces `basepaper/`. Evaluate every row the same way:
256x256, RGB PSNR/SSIM, `last.pth`, same seed.

| Step | Flag | Change |
|---|---|---|
| A0 | (none) | Paper: I_n = I_l^0.8 |
| A1 | `--aux adagamma` | Per-image gamma, clip(0.5 + 0.4*d, 0.5, 0.9), d = (mean+median of max-RGB)/2 |
| A1v | `--aux adagamma_v` | Same gamma, applied to max-RGB only; colour ratios unchanged |

Next steps are added here as further flags (structure loss, brightness target, ...).

Baseline to beat (seed 42): 19.466 dB / 0.8099 SSIM (RGB, epoch 120).
