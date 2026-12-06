from __future__ import annotations
import numpy as np
import cv2
 
 
def _saliency_order(saliency: np.ndarray) -> np.ndarray:
    """Stable descending pixel order (ties broken by raster order). Single source of truth
    for BOTH deletion and insertion so that both always select the same pixels."""
    saliency = np.asarray(saliency, dtype=np.float32)
    if saliency.ndim != 2:
        raise ValueError(f"Expected a 2D saliency map, got shape {saliency.shape}")
    if not np.isfinite(saliency).all():
        raise ValueError("Saliency map contains NaN or infinite values")
    return np.argsort(-saliency.ravel(), kind="stable")
 
 
def _mask_from_order(order: np.ndarray, k: int, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(order.size, dtype=np.uint8)
    if k > 0:
        mask[order[:k]] = 255
    return mask.reshape(shape)
 
 
def create_top_ratio_mask(saliency: np.ndarray, ratio: float) -> np.ndarray:
    """Return a deterministic binary mask containing exactly round(ratio * N) pixels."""
    order = _saliency_order(saliency)
    ratio = float(np.clip(ratio, 0.0, 1.0))
    k = int(round(ratio * order.size))
    return _mask_from_order(order, k, np.asarray(saliency).shape)
 
 
def morphological_close(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
 
 
def dilate_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(mask, k, iterations=1)
 
 
def _apply_morphology(mask, closing_kernel, dilation_kernel, use_closing, use_dilation):
    if mask.max() == 0:
        return mask
    if use_closing:
        mask = morphological_close(mask, closing_kernel)
    if use_dilation:
        mask = dilate_mask(mask, dilation_kernel)
    return mask
 
 
def prepare_morph_mask(
    saliency: np.ndarray,
    ratio: float,
    closing_kernel: int = 9,
    dilation_kernel: int = 11,
    use_closing: bool = True,
    use_dilation: bool = True,
) -> np.ndarray:
    """
    Morphological mask: raw top-k -> (close) -> (dilate).
    NOTE: the final area is LARGER than `ratio`. For fair comparison with other
    strategies use `prepare_area_matched_morph_mask` instead.
    """
    mask = create_top_ratio_mask(saliency, ratio)
    return _apply_morphology(mask, closing_kernel, dilation_kernel, use_closing, use_dilation)
 
 
def prepare_area_matched_morph_mask(
    saliency: np.ndarray,
    ratio: float,
    closing_kernel: int = 9,
    dilation_kernel: int = 11,
    use_closing: bool = True,
    use_dilation: bool = True,
) -> np.ndarray:
    """
    Morphological mask whose FINAL area is as close as possible to (and never above)
    round(ratio * N) pixels.
 
    Closing and dilation are extensive and monotone operators, so for nested top-k masks
    the final area is non-decreasing in k and area(k) >= k. Therefore the largest k with
    area(morph(top_k)) <= target can be found by bisection on [0, target].
    This removes the area confound: every strategy deletes (almost) the same number of
    pixels at the same nominal ratio.
    """
    order = _saliency_order(saliency)
    shape = np.asarray(saliency).shape
    n = order.size
    target = int(round(float(np.clip(ratio, 0.0, 1.0)) * n))
    if target == 0:
        return np.zeros(shape, dtype=np.uint8)
 
    def build(k):
        return _apply_morphology(_mask_from_order(order, k, shape),
                                 closing_kernel, dilation_kernel, use_closing, use_dilation)
 
    def area(m):
        return int((m == 255).sum())
 
    full = build(target)
    if area(full) <= target:          # morphology adds nothing (e.g. target == N)
        return full
    lo, hi = 0, target                # invariant: area(build(lo)) <= target < area(build(hi))
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if area(build(mid)) <= target:
            lo = mid
        else:
            hi = mid
    return build(lo)
 
 
def effective_mask_ratio(mask: np.ndarray) -> float:
    """Fraction of pixels actually masked (255) vs total pixels."""
    return float((mask == 255).sum()) / mask.size
 
 
def changed_pixel_ratio(original: np.ndarray, perturbed: np.ndarray, tolerance: int = 0) -> float:
    """Fraction of spatial pixels whose RGB value changed (incl. changes outside the mask)."""
    diff = np.abs(perturbed.astype(np.int16) - original.astype(np.int16))
    return float(np.any(diff > tolerance, axis=2).mean())
 
 
def context_modified_ratio(mask: np.ndarray, context_kernel: int = 9, pre_blur: bool = True) -> float:
    """Fraction of pixels in the context ring modified before LaMa inference."""
    if not pre_blur or not np.any(mask):
        return 0.0
    if context_kernel < 1 or context_kernel % 2 == 0:
        raise ValueError("context_kernel must be a positive odd integer")
    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (context_kernel, context_kernel))
    context_mask = cv2.dilate(binary_mask, kernel, iterations=1)
    return float(((context_mask > 0) & (binary_mask == 0)).mean())
 