"""Brightness anchor (loss 2) choices. The baseline pixel-wise version flattens texture because F has no texture."""
from dataclasses import replace                                # copy settings with one change

import torch.nn.functional as Fn                               # average pooling

from run1_phase.losses import total_loss                       # five losses, unchanged


def patch_anchor(R, F, k):   # helper
    """Compare k x k patch averages only, so texture inside a patch is free."""
    peak = R.max(dim=1, keepdim=True)[0]                                   # brightest channel of the output
    return (Fn.avg_pool2d(peak, k) - Fn.avg_pool2d(F, k)).abs().mean()     # patch brightness versus target


def loss_total(out, J, cfg):   # helper
    """Total loss with loss 2 as chosen: "pixel" (old), "none" (removed) or "patch"."""
    if cfg.anchor == "pixel":                                              # old behaviour
        return total_loss(out, J, cfg)["L_total"]                          # nothing changes
    rest = total_loss(out, J, replace(cfg, w2=0.0))["L_total"]             # other four losses (loss 2 weight zero)
    if cfg.anchor == "none":                                               # loss 2 removed
        return rest                                                        # nothing replaces it
    return rest + cfg.w2 * patch_anchor(out["R"], out["F"], cfg.anchor_patch)   # loss 2 on patch averages
