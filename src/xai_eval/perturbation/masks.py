from __future__ import annotations
import numpy as np
import cv2



def create_top_ratio_mask(saliency: np.ndarray, ratio: float) -> np.ndarray:
    """Return a deterministic binary mask containing exactly round(ratio * N) pixels."""
    saliency = np.asarray(saliency, dtype=np.float32)
    if saliency.ndim != 2:
        raise ValueError(f"Expected a 2D saliency map, got shape {saliency.shape}")
    if not np.isfinite(saliency).all():
        raise ValueError("Saliency map contains NaN or infinite values")
    ratio = float(np.clip(ratio, 0.0, 1.0))
    n_pixels = saliency.size
    k = int(round(ratio * n_pixels))
    mask = np.zeros(n_pixels, dtype=np.uint8)
    if k > 0:
        order = np.argsort(-saliency.ravel(), kind="stable")
        mask[order[:k]] = 255
    return mask.reshape(saliency.shape)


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


def context_modified_ratio(mask: np.ndarray, context_kernel: int = 9, pre_blur: bool = True) -> float:
    """Fraction of pixels in the context ring modified before LaMa inference."""
    if not pre_blur or not np.any(mask):
        return 0.0
    if context_kernel < 1 or context_kernel % 2 == 0:
        raise ValueError("context_kernel must be a positive odd integer")
    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (context_kernel, context_kernel))
    context_mask = cv2.dilate(binary_mask, kernel, iterations=1)
    context_ring = (context_mask > 0) & (binary_mask == 0)
    return float(context_ring.mean())
