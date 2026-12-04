from __future__ import annotations
import numpy as np
from PIL import Image
import cv2

def perturb(image: np.ndarray, mask: np.ndarray, lama_model, image_size: int | None = None) -> np.ndarray:
    """Inpaint only masked pixels and preserve the original image outside the mask."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an HxWx3 image, got shape {image.shape}")
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} does not match image shape {image.shape[:2]}")
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    if mask.max() == 0:
        return image.copy()
    try:
        generated = np.asarray(lama_model(Image.fromarray(image), Image.fromarray(mask)).convert("RGB"), dtype=np.uint8)
        if generated.shape[:2] != image.shape[:2]:
            generated = cv2.resize(generated, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        result = image.copy()
        result[mask > 0] = generated[mask > 0]
        return result
    except Exception as exc:
        raise RuntimeError(f"LaMa failed for effective mask ratio {(mask > 0).mean():.4f}") from exc
