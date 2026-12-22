# weights

Trained checkpoints of the `fixing_model_phase` model (weights only, no optimiser state). One sub-folder per run.

Use one on any dataset:
`python -m fixing_model_phase.inference --checkpoint fixing_model_phase/weights/<run>/best_eval15.pth --low_dir <images> --save_dir <out> [--high_dir <references>]`

`best_eval15.pth` was chosen with the eval15 reference images (optimistic); `last.pth` was not chosen on anything.
