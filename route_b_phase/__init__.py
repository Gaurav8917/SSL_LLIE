"""route_b_phase: the fixing_model_phase model (old start state, F = atan) + two reference-free consistency rules.

  noise rule       R of (I + extra Gaussian noise)  must equal  R of I           (R of I is the frozen target)
  brightness rule  R of (g * I), g in [0.4, 1]       must equal  R of I           (R of I is the frozen target)

Both rules compare the images after each is scaled to the mean luma of the target, so only structure and colour are compared,
not the overall exposure (the start state brightens a darker image less on purpose).
Nothing here imports from basepaper/, phase5/, phase6/ or fixing_model_phase/."""
