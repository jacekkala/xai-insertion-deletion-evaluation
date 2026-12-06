from __future__ import annotations
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from .models import (
    get_spatial_preprocess,
    strip_spatial_transforms,
)


def load_image(
    path: str,
    size: int = 224,
    resize_size: int | None = None,
    preprocess: transforms.Compose | None = None,
    device: torch.device | None = None,
) -> tuple:
    """Load RGB image with aspect-ratio-preserving Resize + CenterCrop.

    Returns (PIL_cropped, np_uint8 HWC, np_float32 HWC, tensor NCHW).
    """
    if device is None:
        device = torch.device("cpu")

    raw_pil = Image.open(path).convert("RGB")
    spatial_tf = get_spatial_preprocess(image_size=size, resize_size=resize_size)
    tensor_tf = strip_spatial_transforms(preprocess)

    pil = spatial_tf(raw_pil)
    np_uint8 = np.array(pil, dtype=np.uint8)
    np_float = np_uint8.astype(np.float32) / 255.0
    tensor = tensor_tf(pil).unsqueeze(0).to(device)
    return pil, np_uint8, np_float, tensor