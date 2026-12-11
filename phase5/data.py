"""Data for Phase 5, including the validation / design-selection split of v4 section 9.

v4: 50 images are held out of LOL-v1 our485/low as a validation split. The external test sets (eval15, ...)
are not used for any choice during training. Which 50 images is not stated in v4: here they are drawn with a
fixed seed from the sorted file names and the list is saved (split.json) next to the run.
"""
import json
import os
import random

import torch
from torch.utils.data import Dataset

from . import _ABLATION  # noqa: F401
from s2unet.dataset import list_images, load_image  # noqa: E402


def make_split(train_dir: str, val_count: int, seed: int):
    paths = list_images(train_dir)
    names = [os.path.basename(p) for p in paths]
    if val_count <= 0:
        return names, []
    if val_count >= len(names):
        raise ValueError(f"val_count {val_count} must be smaller than the {len(names)} images found")
    rng = random.Random(seed)
    val = sorted(rng.sample(names, val_count))
    val_set = set(val)
    return [n for n in names if n not in val_set], val


def save_split(path: str, train_names, val_names, seed: int):
    with open(path, "w") as fh:
        json.dump({"split_seed": seed, "n_train": len(train_names), "n_val": len(val_names),
                   "train": train_names, "val": val_names}, fh, indent=1)


class NamedLowDataset(Dataset):
    """Low-light images only, restricted to a list of file names."""

    def __init__(self, low_dir: str, names, size: int = 256):
        self.low_dir, self.names, self.size = low_dir, list(names), size

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return {"low": load_image(os.path.join(self.low_dir, self.names[i]), self.size), "name": self.names[i]}


class NamedPairDataset(Dataset):
    """Low / high pairs by identical file name, restricted to a list of names."""

    def __init__(self, low_dir: str, high_dir: str, names, size=256):
        self.low_dir, self.high_dir, self.names, self.size = low_dir, high_dir, list(names), size
        missing = [n for n in self.names if not os.path.exists(os.path.join(high_dir, n))]
        if missing:
            raise FileNotFoundError(f"{len(missing)} names have no reference in {high_dir}, e.g. {missing[:3]}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        return {"low": load_image(os.path.join(self.low_dir, n), self.size),
                "high": load_image(os.path.join(self.high_dir, n), self.size), "name": n}
