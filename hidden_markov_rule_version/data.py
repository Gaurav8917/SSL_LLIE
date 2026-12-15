"""Data for Phase 6 at NATIVE resolution (no resize), so the noise level the estimator sees is the real one.

NativeDataset(low_dir, names, high_dir=None, patch=None, random_crop=False)
  patch None            : the whole image (any size; the U-Net pads internally)
  patch=P, random_crop  : a random P x P crop (training)
  patch=P, not random   : the centre P x P crop (fixed; used for the w4 calculation)
Nothing is added to the image: no noise, no flip, no colour change.
"""
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _read(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).contiguous()


class NativeDataset(Dataset):
    def __init__(self, low_dir, names, high_dir=None, patch=None, random_crop=False):
        self.low_dir, self.high_dir, self.names = low_dir, high_dir, list(names)
        self.patch, self.random_crop = patch, random_crop

    def __len__(self):
        return len(self.names)

    def _crop(self, tensors):
        if self.patch is None:
            return tensors
        h, w = tensors[0].shape[-2:]
        p = min(self.patch, h, w)
        if self.random_crop:
            y, x = random.randint(0, h - p), random.randint(0, w - p)
        else:
            y, x = (h - p) // 2, (w - p) // 2
        return [t[..., y:y + p, x:x + p] for t in tensors]

    def __getitem__(self, i):
        n = self.names[i]
        low = _read(os.path.join(self.low_dir, n))
        if self.high_dir is None:
            return {"low": self._crop([low])[0], "name": n}
        high = _read(os.path.join(self.high_dir, n))
        low, high = self._crop([low, high])
        return {"low": low, "high": high, "name": n}
