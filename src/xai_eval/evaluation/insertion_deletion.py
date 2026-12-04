from __future__ import annotations
import numpy as np
from typing import Callable
from ..perturbation import masks as mask_utils


def _make_background(
    image: np.ndarray,
    saliency: np.ndarray,
    strategy: str,
    perturb_fn: Callable,
    bg_ratio: float = 0.40,
) -> np.ndarray:
    """Create static background for Insertion (computed once per image/strategy)."""
    if strategy == "zeros":
        return np.zeros_like(image)
    else:
        mask = mask_utils.create_top_ratio_mask(saliency, bg_ratio)
        return perturb_fn(image, mask)
    

def compute_curves(image: np.ndarray, saliency: np.ndarray, perturb_fn: Callable, mask_fn: Callable, get_confidence_fn: Callable, 
                   class_idx: int, n_steps: int = 21, insertion_background: np.ndarray | None = None) -> dict:
    if n_steps < 2:
        raise ValueError("n_steps must be at least 2")
    if image.ndim != 3 or image.shape[:2] != saliency.shape:
        raise ValueError(f"Image shape {image.shape} and saliency shape {saliency.shape} are incompatible")
    nominal_ratios = np.linspace(0.0, 1.0, n_steps)
    insertion_background = np.zeros_like(image) if insertion_background is None else insertion_background
    if insertion_background.shape != image.shape:
        raise ValueError("Insertion background must have the same shape as the input image")
    deletion_images, insertion_images = [], []
    deletion_mask_ratios, deletion_changed_ratios, insertion_ratios = [], [], []
    for ratio in nominal_ratios:
        deletion_mask = mask_fn(saliency, float(ratio))
        deletion_image = image.copy() if ratio == 0.0 or deletion_mask.max() == 0 else perturb_fn(image, deletion_mask)
        insertion_mask = mask_utils.create_top_ratio_mask(saliency, float(ratio)).astype(bool)
        insertion_image = insertion_background.copy()
        insertion_image[insertion_mask] = image[insertion_mask]
        deletion_images.append(deletion_image)
        insertion_images.append(insertion_image)
        deletion_mask_ratios.append(mask_utils.effective_mask_ratio(deletion_mask))
        deletion_changed_ratios.append(mask_utils.changed_pixel_ratio(image, deletion_image, tolerance=1))
        insertion_ratios.append(float(insertion_mask.mean()))
    return {
        "nominal_ratios": nominal_ratios,
        "deletion_mask_ratios": np.asarray(deletion_mask_ratios, dtype=float),
        "deletion_changed_ratios": np.asarray(deletion_changed_ratios, dtype=float),
        "insertion_ratios": np.asarray(insertion_ratios, dtype=float),
        "deletion_scores": np.asarray(get_confidence_fn(deletion_images, class_idx), dtype=float),
        "insertion_scores": np.asarray(get_confidence_fn(insertion_images, class_idx), dtype=float)
    }
