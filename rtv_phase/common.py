"""Steps shared by training, testing and preview: dark image -> (L, R) -> clean R -> J."""
import torch                                                   # tensors

from run1_phase.data import list_names, load_image             # read image folders

from .rtv import illumination, reflectance                     # fixed decomposition


@torch.no_grad()
def decompose_folder(folder, cfg, device):   # helper
    """Returns names, dark images (8-bit) and RTV illumination maps of every image in a folder."""
    names = list_names(folder)                                                        # sorted file names
    images, lights = [], []                                                           # results
    for n in names:                                                                   # one image at a time, native size
        image = load_image(f"{folder}/{n}").unsqueeze(0).to(device)                   # dark image I
        images.append((image * 255).round().to(torch.uint8).cpu())                    # stored as 8-bit
        lights.append(illumination(image, cfg).half().cpu())                          # L, half precision
    return names, images, lights   # result


@torch.no_grad()
def clean_image(rdm, image, L, cfg):   # helper
    """J = RDM(I / L) x L : denoise the reflectance, then put the dark illumination back."""
    R = reflectance(image, L, cfg)                             # noisy reflectance
    return (rdm(R) * L).clamp(0.0, 1.0)                        # clean dark image
