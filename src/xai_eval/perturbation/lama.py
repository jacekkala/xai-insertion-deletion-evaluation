from __future__ import annotations
import numpy as np
from PIL import Image


def perturb(
    image: np.ndarray,
    mask: np.ndarray,
    lama_model,
    image_size: int = 224,
) -> np.ndarray:
    """
    Inpaint masked region with LaMa.
    Falls back to blurred fill if LaMa fails or mask is empty.
    """
    if mask.max() == 0:
        return image.copy()
    try:
        pil_img = Image.fromarray(image)
        pil_mask = Image.fromarray(mask)
        result = lama_model(pil_img, pil_mask)
        return np.array(result.resize((image_size, image_size))).astype(np.uint8)
    except Exception as e:
        raise RuntimeError(
            f"LaMa inpainting failed for mask ratio "
            f"{float((mask > 0).mean()):.4f}"
        ) from e
