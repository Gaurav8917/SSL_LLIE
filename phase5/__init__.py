"""Phase 5: prior-anchored zero-reference Retinex decomposition (proposal v4).

Built on the SSL_LLIE base code: the proximal networks, attention modules, Poisson re-noising,
metrics and checkpoint helpers are imported from ablation/s2unet.  Nothing in ablation/ is changed.
"""
import os
import sys

_ABLATION = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ablation")
if _ABLATION not in sys.path:
    sys.path.insert(0, _ABLATION)
