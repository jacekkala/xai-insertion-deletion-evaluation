from __future__ import annotations
import numpy as np


def perturb(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace masked pixels with zeros (black)."""
    result = image.copy()
    result[mask > 0] = 0
    return result
