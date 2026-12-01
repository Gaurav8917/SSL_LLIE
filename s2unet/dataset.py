"""
Datasets.

Paper, Sec. IV-A2:
    "we use 485 training samples from the LOL dataset [43] as the training set
     ... unsupervised methods (including our method) use only the 485 low-light
     images from these pairs."

So training reads ONLY the low-light folder.  No normal-light image is opened
at training time anywhere in this codebase; the high-light folder is used by
evaluate.py alone, to compute PSNR/SSIM.

Paper, Sec. IV-A1:
    "all images are resized to 256x256 and no data augmentation strategy is
     used."
"""

import os
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def list_images(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")
    names = sorted(
        f for f in os.listdir(directory)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    )
    if not names:
        raise FileNotFoundError(f"No images found in: {directory}")
    return [os.path.join(directory, n) for n in names]


def load_image(path: str, size: Optional[int] = None) -> torch.Tensor:
    """Read an image as a float tensor (3, H, W) in [0, 1]."""
    image = Image.open(path).convert("RGB")
    if size is not None:
        image = image.resize((size, size), Image.BICUBIC)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class LowLightTrainDataset(Dataset):
    """Low-light images only.  Self-supervised training set."""

    def __init__(self, low_dir: str, size: int = 256,
                 random_crop: bool = False):
        self.paths = list_images(low_dir)
        self.size = size
        # random_crop=True: cut a size x size patch from the NATIVE-resolution
        # image instead of resizing.  Resizing smooths the sensor noise and
        # correlates neighbouring pixels, which breaks the independence the
        # three-view (Neighbor2Neighbor) sampling relies on.
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        if not self.random_crop:
            return {"low": load_image(path, self.size),
                    "name": os.path.basename(path)}
        image = load_image(path, None)
        _, h, w = image.shape
        s = self.size
        if h < s or w < s:                       # tiny image: fall back to resize
            return {"low": load_image(path, s), "name": os.path.basename(path)}
        top = int(torch.randint(0, h - s + 1, (1,)))
        left = int(torch.randint(0, w - s + 1, (1,)))
        return {"low": image[:, top:top + s, left:left + s].contiguous(),
                "name": os.path.basename(path)}


class PairedTestDataset(Dataset):
    """Low-light / normal-light pairs, for PSNR and SSIM only.

    Pairing is by file name.  If names differ between the two folders, the
    sorted order is used instead and a warning is printed by evaluate.py.
    """

    def __init__(self, low_dir: str, high_dir: str, size: Optional[int] = 256):
        self.low_paths = list_images(low_dir)
        self.high_paths = list_images(high_dir)
        if len(self.low_paths) != len(self.high_paths):
            raise ValueError(
                f"{len(self.low_paths)} low-light images but "
                f"{len(self.high_paths)} normal-light images."
            )
        by_name = {os.path.basename(p): p for p in self.high_paths}
        if all(os.path.basename(p) in by_name for p in self.low_paths):
            self.high_paths = [by_name[os.path.basename(p)]
                               for p in self.low_paths]
        self.size = size

    def __len__(self) -> int:
        return len(self.low_paths)

    def __getitem__(self, index: int):
        return {
            "low": load_image(self.low_paths[index], self.size),
            "high": load_image(self.high_paths[index], self.size),
            "name": os.path.basename(self.low_paths[index]),
        }


class UnpairedTestDataset(Dataset):
    """Low-light images with no reference (LIME, MEF, NPE, DICM, VV)."""

    def __init__(self, low_dir: str, size: Optional[int] = None):
        self.paths = list_images(low_dir)
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        return {"low": load_image(self.paths[index], self.size),
                "name": os.path.basename(self.paths[index])}
