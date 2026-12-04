from __future__ import annotations
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from .models import get_preprocess


def load_image(
    path: str,
    size: int = 224,
    preprocess: transforms.Compose | None = None,
    device: torch.device | None = None,
) -> tuple:
    """Load image; return (PIL, np.uint8 HWC, np.float32 HWC, tensor NCHW)."""
    if preprocess is None:
        preprocess = get_preprocess(size)
    if device is None:
        device = torch.device("cpu")
    pil = Image.open(path).convert("RGB").resize((size, size), resample=Image.Resampling.BICUBIC)
    np_uint8 = np.array(pil)
    np_float = np_uint8.astype(np.float32) / 255.0
    tensor = preprocess(pil).unsqueeze(0).to(device)
    return pil, np_uint8, np_float, tensor
