"""hidden_markov_rule_version: Phase 6 plus a reference-free Hidden-Markov-Random-Field "rule" (2026-12-15).

Everything in the Phase 6 recipe is copied unchanged (model, start state, losses 1-7, output steps). The only additions:
  hmm.py                 2-state HMRF (noise/flat vs structure) on the luma gradient of R_start, solved per image by EM + mean field. No learned weights.
  --smooth_gate hmm      the luma part of Loss 4 (split) is weighted by 1 - P(structure)   (replaces the coherence gate)
  --edge_mask hmm        the mask M of Loss 5 (edge keeping) is P(structure) > 0.5          (replaces gradient > tau)
Both switches are OFF by default, so with defaults this folder behaves exactly like phase6.
Nothing in basepaper/, ablation/, phase5/ or phase6/ is changed.
"""
from phase5 import _BASE  # noqa: F401  (puts basepaper/ on sys.path)
