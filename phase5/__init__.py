"""Phase 5: prior-anchored zero-reference Retinex decomposition (proposal v4).

Built on the SSL_LLIE base code: the proximal networks, attention modules, Poisson re-noising, loss helpers,
metrics and checkpoint helpers are imported from basepaper/s2unet (the S2UNet replication, paper method only).
Nothing in basepaper/ or ablation/ is changed.
"""
import os
import sys

_BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "basepaper")
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)
