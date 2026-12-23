# matlab_start_state

MATLAB versions of the start state, used to look at the images and to measure fine detail (`hp`) and noise on one image before any training.
They need the Image Processing Toolbox (R2018b or newer). Set `low_path` and `gt_path` at the top of each file.

| file | what it does |
|---|---|
| `route_a_start.m` | **Route A (the one now in `route_a_phase/`)**: illumination `Ls` = bilateral(max-RGB), reflectance `R = I / Ls`, enhanced image `R .* F(Ls)`. Black pixels are filled from their neighbours. Prints detail (`hp`), noise level and brightness against the reference. |
| `start_state_v2.m` | Earlier variant: `R = (I / L0) * F * D`, where `D` is a noise-gated detail ratio (`k_tau` sets the gate). Kept for comparison. |

Result of `route_a_start.m` on one LOL eval15 image (single image, not a general result):
hp 0.1534 (reference 0.0643), noise level 0.0866 (reference 0.0207), mean brightness 0.337 (reference 0.342), hp of `L_start` 0.0330.
So texture moved to R, but the noise came with it (4.2x the reference).
