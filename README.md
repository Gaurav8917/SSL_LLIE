# S2UNet-LLIE

Self-supervised low-light image enhancement based on a replication of S2UNet
(Liu et al., IEEE TIP 2026), with experimental additions:

- **GAP-M1** - leak-free three-view Neighbor2Neighbor sampling instead of gamma + Poisson
  (`use_checkerboard`, `n2n_reg_weight`)
- **GAP-A2** - noise estimator trained with a proper Gaussian NLL on the cross-view residual
  (`use_noise_estimator`, `noise_weight`)
- **GAP-L3** - asymmetric exposure loss (`use_asym_exposure`)

This repository contains the `s2unet` package only. `config.py` and `train.py` are expected
in the parent folder; the options above are read from `cfg.degradation` / `cfg.loss`
with baseline defaults.

Sanity checks (run from the folder containing `config.py`):

    python -m s2unet.selfcheck
