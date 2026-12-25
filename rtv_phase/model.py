"""U-Net on the start state (same network as the baseline) and the final output step."""
import torch                                                               # tensors
import torch.nn as nn                                                      # module base

from run1_phase.model import SmallUNet, exposure_hold, project_st          # baseline network and brightness matching

from .config import Config                                                 # settings
from .start import build_start                                             # start state from (J, L)


class RtvNet(nn.Module):   # network
    def __init__(self, cfg: Config):   # helper
        super().__init__()                                                 # set up the module
        self.cfg = cfg                                                     # keep settings
        self.net = SmallUNet(cfg)                                          # 128,872 parameters, last layer starts at zero

    def forward(self, J, L):   # helper
        st = build_start(J, L, self.cfg)                                   # brightened start image and illumination
        d = self.net(torch.cat([st["R_start"], st["L_start"]], dim=1))     # predicted corrections
        E = project_st(st["R_start"] + d[:, :3], 0.0, 1.0)                 # corrected image
        L_ref = project_st(st["L_start"] + d[:, 3:], 0.0, 1.0)             # corrected illumination
        return {**st, "R": E, "L": L_ref}                                  # losses call these R and L

    @torch.no_grad()
    def enhance(self, J, L):   # helper
        out = self(J, L)                                                   # run the network
        return exposure_hold(out["R"], out["R_start"])                     # match average brightness to the start
