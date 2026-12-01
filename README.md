# SSL_LLIE

Self-supervised low-light image enhancement on top of S2UNet
(Liu et al., "Self-Supervised Unfolding Network With Shared Reflectance Learning
for Low-Light Image Enhancement", IEEE TIP 2026).

- `basepaper/`  S2UNet exactly as in the paper (seed-42 result in `basepaper/seed42_run`).
- `ablation/`   the same code with one switch per change; defaults equal the paper.

Earlier work (three-view sampling, noise estimator, diagnostics, adaptive targets)
is kept on the branch `archive-gap-novelty`.
