"""Phase 6: Retinex decomposition with the enhancement inside R (step-by-step design agreed with the user, 2026-12-13).

Built on the SSL_LLIE base code: HE, metrics and checkpoint helpers come from basepaper/s2unet (paper-only S2UNet code).
Nothing in basepaper/, ablation/ or phase5/ is changed. Phase 5 pieces that were tested are imported, not copied
(data split, x*exp(-lambda x) smoothness).
"""
from phase5 import _BASE  # noqa: F401  (puts basepaper/ on sys.path)
