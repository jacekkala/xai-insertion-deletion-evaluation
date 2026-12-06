from __future__ import annotations
import numpy as np
from typing import Callable
from ..perturbation import masks as mask_utils
 
 
def compute_curves(image: np.ndarray, saliency: np.ndarray, perturb_fn: Callable, mask_fn: Callable,
                   get_confidence_fn: Callable, class_idx: int, n_steps: int = 21,
                   insertion_background: np.ndarray | None = None,
                   ood_fn: Callable | None = None) -> dict:
    if n_steps < 2:
        raise ValueError("n_steps must be at least 2")
    if image.ndim != 3 or image.shape[:2] != saliency.shape:
        raise ValueError(f"Image shape {image.shape} and saliency shape {saliency.shape} are incompatible")
    nominal_ratios = np.linspace(0.0, 1.0, n_steps)
    insertion_background = np.zeros_like(image) if insertion_background is None else insertion_background
    if insertion_background.shape != image.shape:
        raise ValueError("Insertion background must have the same shape as the input image")
    deletion_images, insertion_images = [], []
    del_mask_r, del_changed_r, ins_r = [], [], []
    for ratio in nominal_ratios:
        deletion_mask = mask_fn(saliency, float(ratio))
        deletion_image = (image.copy() if ratio == 0.0 or deletion_mask.max() == 0
                          else perturb_fn(image, deletion_mask))
        insertion_mask = mask_utils.create_top_ratio_mask(saliency, float(ratio)).astype(bool)
        insertion_image = insertion_background.copy()
        insertion_image[insertion_mask] = image[insertion_mask]
        deletion_images.append(deletion_image)
        insertion_images.append(insertion_image)
        del_mask_r.append(mask_utils.effective_mask_ratio(deletion_mask))
        del_changed_r.append(mask_utils.changed_pixel_ratio(image, deletion_image, tolerance=1))
        ins_r.append(float(insertion_mask.mean()))

    result = {
        "nominal_ratios": nominal_ratios,
        "deletion_mask_ratios": np.asarray(del_mask_r, dtype=float),
        "deletion_changed_ratios": np.asarray(del_changed_r, dtype=float),
        "insertion_ratios": np.asarray(ins_r, dtype=float),
        "deletion_scores": np.asarray(get_confidence_fn(deletion_images, class_idx), dtype=float),
        "insertion_scores": np.asarray(get_confidence_fn(insertion_images, class_idx), dtype=float),
    }

    if ood_fn is not None:
        raw_ood = ood_fn(deletion_images, class_idx)
        if not isinstance(raw_ood, dict) or not raw_ood:
            raise ValueError("ood_fn must return a non-empty dict of score arrays")
        result["deletion_ood"] = {
            key: np.asarray(scores, dtype=float) for key, scores in raw_ood.items()
        }

    return result