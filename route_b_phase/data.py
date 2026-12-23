"""Training data: ONLY the low-light images are opened. Nothing is added (no noise, no flip, no colour change).
Each image is resized to size x size (bicubic) for training; testing and monitoring use the native resolution."""
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def list_names(directory: str):
    """Sorted image file names of a folder."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")
    names = sorted(f for f in os.listdir(directory) if f.lower().endswith(IMAGE_EXTENSIONS))
    if not names:
        raise FileNotFoundError(f"No images found in: {directory}")
    return names


def load_image(path: str, size: int = None) -> torch.Tensor:
    """RGB image as a float tensor (3,H,W) in [0,1]; resized to size x size (bicubic) if size is given."""
    image = Image.open(path).convert("RGB")
    if size is not None:
        image = image.resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


class LowLightDataset(Dataset):
    """Low-light training images (self-supervised: no reference image is read)."""

    def __init__(self, low_dir: str, size: int = 256):
        self.low_dir, self.size, self.names = low_dir, size, list_names(low_dir)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return {"low": load_image(os.path.join(self.low_dir, self.names[i]), self.size)}
