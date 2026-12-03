from __future__ import annotations
import numpy as np
import cv2


def create_top_ratio_mask(saliency: np.ndarray, ratio: float) -> np.ndarray:
    """Binary mask of top-ratio pixels by saliency value. Returns uint8, 255=masked."""
    if ratio <= 0.0:
        return np.zeros(saliency.shape, dtype=np.uint8)
    if ratio >= 1.0:
        return np.ones(saliency.shape, dtype=np.uint8) * 255
    threshold = np.quantile(saliency, 1.0 - ratio)
    return (saliency >= threshold).astype(np.uint8) * 255


def morphological_close(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def dilate_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(mask, k, iterations=1)


def prepare_morph_mask(
    saliency: np.ndarray,
    ratio: float,
    closing_kernel: int = 9,
    dilation_kernel: int = 11,
    use_closing: bool = True,
    use_dilation: bool = True,
) -> np.ndarray:
    """
    Create morphological mask from saliency map.
    Pipeline: raw_mask → (optional close) → (optional dilate).
    """
    mask = create_top_ratio_mask(saliency, ratio)
    if mask.max() == 0:
        return mask
    if use_closing:
        mask = morphological_close(mask, closing_kernel)
    if use_dilation:
        mask = dilate_mask(mask, dilation_kernel)
    return mask


def effective_mask_ratio(mask: np.ndarray) -> float:
    """Fraction of pixels actually masked (255) vs total pixels."""
    return float((mask == 255).sum()) / mask.size


def changed_pixel_ratio(
    original: np.ndarray,
    perturbed: np.ndarray,
    tolerance: int = 0,
) -> float:
    """
    Fraction of spatial pixels whose RGB value changed.
    This captures all modifications, including changes outside the explicit
    inpainting mask, e.g. Morph+LaMa context pre-blur.
    """
    diff = np.abs(
        perturbed.astype(np.int16) - original.astype(np.int16)
    )
    changed = np.any(diff > tolerance, axis=2)
    return float(changed.mean())
