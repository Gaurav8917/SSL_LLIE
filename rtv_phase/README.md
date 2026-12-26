# rtv_phase: static RTV illumination + reflectance denoising

1. RTV smooths the **dark image**; max over RGB gives illumination L.
2. **Reflectance** R = dark image / L (values above 1 kept).
3. RDM, trained on reflectance, cleans it.
4. Brightness target F comes from L.
5. **Start image** = clean reflectance x F.
6. U-Net (retrained) corrects it; five losses as in the baseline; reconstruction rebuilds clean R x L.
7. Mean brightness matched to step 5.

Static RTV learns nothing. Learnable RTV is a later step. **Not yet measured on real data.**

## Look first (no training)
`python -m rtv_phase.preview --lol_dir <LOL> --out preview.png`

## Train and test
`train_rdm` (RTV + RDM) -> `train` (U-Net) -> `evaluate`. CPU test: `python -m rtv_phase.smoke_test`.

## To state in the paper
- The dark image is divided by its 99.5 % brightness before RTV and multiplied back (RTV depends on scale).
- RTV here does not halve lambda, unlike the authors' MATLAB code.
- Credits: RTV (Xu et al. 2012), RDM (NSR-NET, Gao et al. 2026), ZS-N2N pair loss.
- eval15 is used to monitor training; evaluate uses last.pth by default.

## Known limits
- Scenes with large lamps: the 99.5 % scaling stops helping, so more texture can stay in L.
- Noise in reflectance is much stronger in dark areas; RDM may clean it unevenly.

## Loss 2 choice

`train.py --anchor pixel|none|patch` (default `pixel`, the old loss). `none` removes loss 2. `patch` compares 8 x 8 averages (`--anchor_patch`). Not yet run on real data.
