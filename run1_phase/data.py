"""Training data: ONLY the low-light images are opened (self-supervised). Each image is cleaned at its NATIVE size (clean.py),
then resized to size x size (bicubic). This is done once, before training, and kept in memory. Testing uses the native size.
With clean_train=False (diagnostic run, --train_on_raw) the network trains on the ORIGINAL dark images, resized exactly as in
fixing_model_phase; the constant c is still measured on the cleaned images, and testing still cleans."""
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from .clean import clean_input
from .config import Config
from .target import target_samples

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


def resize_bicubic(image: torch.Tensor, size: int) -> torch.Tensor:
    """(3,H,W) float in [0,1] -> (3,size,size): the same PIL bicubic resize as load_image, but on floats (no 8-bit rounding after cleaning)."""
    planes = [np.asarray(Image.fromarray(c.numpy()).resize((size, size), Image.BICUBIC)) for c in image]
    return torch.from_numpy(np.stack(planes)).clamp(0.0, 1.0)


class CleanedLowLightDataset(Dataset):
    """Low-light training images in memory: cleaned J (default) or original I (clean_train=False).
    `target_stats` holds what target.set_c needs (always measured on J at native size, so c does not depend on the switch)."""

    def __init__(self, low_dir: str, cfg: Config, size: int = 256, device="cpu", clean_train: bool = True):
        self.names, self.images, self.target_stats = list_names(low_dir), [], []
        for n in tqdm(self.names, desc="preparing the training images", leave=False):
            J = clean_input(load_image(os.path.join(low_dir, n)).unsqueeze(0).to(device), cfg)
            ratios, old_mean = target_samples(J, cfg)
            self.target_stats.append((ratios.cpu(), old_mean))
            if clean_train:
                self.images.append(resize_bicubic(J.squeeze(0).cpu(), size))
            else:
                self.images.append(load_image(os.path.join(low_dir, n), size))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return {"low": self.images[i]}
