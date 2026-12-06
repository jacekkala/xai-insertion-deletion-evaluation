from __future__ import annotations
import numpy as np
import cv2


def perturb(image: np.ndarray, mask: np.ndarray, kernel_size: int = 51, sigma: float = 50.0) -> np.ndarray:
    """Replace masked pixels with heavily blurred version."""
    active = mask > 0
    if not np.any(active):
        return image.copy()
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    result = image.copy()
    result[active] = blurred[active]
    return result
