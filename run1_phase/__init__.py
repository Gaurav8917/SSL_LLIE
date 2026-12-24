"""run1_phase: the fixing_model_phase model with three changes (Run 1 of the redesign plan).

  1. the dark input I is cleaned with wavelet shrinkage before anything else  (clean.py)
  2. the brightness target F uses the image's own typical brightness           (prep.py, target.py)
  3. the start learning rate is 1e-3 instead of 3e-3                           (train.py)
The network and the five losses are unchanged. Nothing here imports from the other folders of this repository."""
