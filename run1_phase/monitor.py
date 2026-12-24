"""Display-only monitoring on eval15 (it USES the reference images, only to show numbers; nothing is chosen or tuned from it).
  * every epoch : PSNR / SSIM of the whole eval15 in the AUTHORS' protocol (native size, RGB, 8-bit output files, data_range 1.0)
  * every N epochs: one test image (493.png) is enhanced and added to a comparison panel."""
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure

from .clean import clean_input
from .data import list_names, load_image


def to_uint8(R: torch.Tensor) -> np.ndarray:
    """R (1,3,H,W) in [0,1] -> (H,W,3) uint8, exactly like the authors' test.py (multiply by 255, TRUNCATE)."""
    return (R.squeeze(0).cpu().clamp(0, 1).numpy() * 255.0).clip(0, 255).astype("uint8").transpose(1, 2, 0)


def from_uint8(a: np.ndarray, device) -> torch.Tensor:
    """(H,W,3) uint8 file -> (1,3,H,W) float in [0,1] (what ToTensor() gives)."""
    return torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)


def score(enhanced_u8: np.ndarray, gt: torch.Tensor, device):
    """(PSNR, SSIM) of one 8-bit enhanced image against its reference gt (1,3,H,W)."""
    e = from_uint8(enhanced_u8, device)
    return (peak_signal_noise_ratio(e, gt, data_range=1.0).item(),
            structural_similarity_index_measure(e, gt, data_range=1.0).item())


class Eval15:
    """Holds the eval15 pairs in memory (15 images) and scores a model on them."""

    def __init__(self, low_dir: str, high_dir: str, device):
        self.device, self.names = device, list_names(low_dir)
        self.low = [load_image(os.path.join(low_dir, n)).unsqueeze(0).to(device) for n in self.names]
        self.high = [load_image(os.path.join(high_dir, n)).unsqueeze(0).to(device) for n in self.names]

    @torch.no_grad()
    def mean_scores(self, model):
        """Mean PSNR / SSIM over eval15 for model.enhance (with exposure hold), authors' protocol."""
        was = model.training
        model.eval()
        ps, ss = [], []
        for x, g in zip(self.low, self.high):
            p, s = score(to_uint8(model.enhance(x)), g, self.device)
            ps.append(p)
            ss.append(s)
        model.train(was)
        return float(np.mean(ps)), float(np.mean(ss))


def _font(size=14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                      # old Pillow
        return ImageFont.load_default()


class ProgressPanel:
    """One comparison panel of ONE test image. Fixed tiles first (input | R_start | reference), then one tile per checkpoint epoch.
    Each tile has a caption: name and PSNR / SSIM against the reference (display only)."""

    def __init__(self, low_dir, high_dir, name, out_dir, device, cols=4, tile_w=300):
        self.name, self.out_dir, self.device, self.cols, self.tile_w = name, out_dir, device, cols, tile_w
        if name not in list_names(low_dir):
            raise FileNotFoundError(f"{name} not found in {low_dir}")
        self.low = load_image(os.path.join(low_dir, name)).unsqueeze(0).to(device)
        self.gt = load_image(os.path.join(high_dir, name)).unsqueeze(0).to(device)
        self.tiles = []                    # list of (caption, uint8 image)
        os.makedirs(os.path.join(out_dir, "panels"), exist_ok=True)

    def _add(self, label, u8):
        p, s = score(u8, self.gt, self.device)
        self.tiles.append((f"{label}  PSNR {p:.2f}  SSIM {s:.3f}", u8))
        return p, s

    @torch.no_grad()
    def start(self, model):
        """Fixed tiles: the dark input, the start state R_start (before any training) and the reference."""
        model.eval()
        r_start = model(clean_input(self.low, model.cfg))["R_start"]
        model.train()
        self._add("input (dark)", to_uint8(self.low))
        self._add("R_start (cleaned, no training)", to_uint8(r_start))
        self.tiles.append(("reference (GT)", to_uint8(self.gt)))

    @torch.no_grad()
    def add_epoch(self, model, epoch):
        """Enhance the test image with the current model, save it, redraw the panel. Returns the image's (PSNR, SSIM)."""
        was = model.training
        model.eval()
        u8 = to_uint8(model.enhance(self.low))
        model.train(was)
        Image.fromarray(u8).save(os.path.join(self.out_dir, "panels", f"{os.path.splitext(self.name)[0]}_epoch_{epoch:03d}.png"))
        p, s = self._add(f"epoch {epoch}", u8)
        self.draw()
        return p, s

    def draw(self):
        """Grid of all tiles, saved as panels/panel_progress.png (and shown in a notebook)."""
        font = _font(14)
        cap_h = 22
        h0, w0 = self.tiles[0][1].shape[:2]
        tw, th = self.tile_w, int(round(self.tile_w * h0 / w0))
        rows = -(-len(self.tiles) // self.cols)
        canvas = Image.new("RGB", (self.cols * tw, rows * (th + cap_h)), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for i, (cap, u8) in enumerate(self.tiles):
            x, y = (i % self.cols) * tw, (i // self.cols) * (th + cap_h)
            canvas.paste(Image.fromarray(u8).resize((tw, th), Image.LANCZOS), (x, y + cap_h))
            d.text((x + 4, y + 3), cap, fill=(0, 0, 0), font=font)
        path = os.path.join(self.out_dir, "panels", "panel_progress.png")
        canvas.save(path)
        try:                               # show the panel only when running inside a notebook (via %run); a "!python" subprocess cannot draw images
            from IPython import get_ipython
            if get_ipython() is not None:
                from IPython.display import display
                display(canvas)
        except ImportError:
            pass
        return path
