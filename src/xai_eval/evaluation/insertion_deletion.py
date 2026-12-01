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


def compute_curves(
    image: np.ndarray,
    saliency: np.ndarray,
    perturb_fn: Callable,
    get_confidence_fn: Callable,
    class_idx: int,
    n_steps: int = 21,
    use_morph_mask: bool = False,
    morph_kwargs: dict | None = None,
    strategy: str = "generic",
) -> dict:
    """
    Compute deletion and insertion curves for one image.

    Args:
        image: uint8 H×W×3
        saliency: float32 H×W in [0,1]
        perturb_fn: callable(image, mask) → uint8 H×W×3
        get_confidence_fn: callable(list[np.ndarray], class_idx) → np.ndarray
        class_idx: target class index
        n_steps: number of ratio steps including 0 and 1
        use_morph_mask: use morphological mask instead of raw top-k
        morph_kwargs: keyword args for prepare_morph_mask
        strategy: strategy name for background creation

    Returns:
        dict with ratios, effective_ratios, deletion_scores, insertion_scores, deletion_auc, insertion_auc
    """
    steps_grid = np.linspace(0.0, 1.0, n_steps)
    flat_indices = np.argsort(saliency.flatten())[::-1]
    total_pixels = saliency.size
    h, w = saliency.shape

    background = _make_background(image, saliency, strategy, perturb_fn, bg_ratio=0.40)

    del_imgs, ins_imgs = [], []
    effective_ratios = []

    for ratio in steps_grid:
        k = int(ratio * total_pixels)
        mask_flat = np.zeros(total_pixels, dtype=bool)
        if k > 0:
            mask_flat[flat_indices[:k]] = True
        raw_mask = mask_flat.reshape(h, w).astype(np.uint8) * 255

        if use_morph_mask and ratio > 0.0 and ratio < 0.90:
            kwargs = morph_kwargs or {}
            eff_mask = mask_utils.prepare_morph_mask(saliency, ratio, **kwargs)
        else:
            eff_mask = raw_mask

        effective_ratios.append(mask_utils.effective_mask_ratio(eff_mask))

        del_img = perturb_fn(image, eff_mask) if eff_mask.max() > 0 else image.copy()
        del_imgs.append(del_img)

        ins_img = background.copy()
        ins_img[mask_flat.reshape(h, w)] = image[mask_flat.reshape(h, w)]
        ins_imgs.append(ins_img)

    del_scores = get_confidence_fn(del_imgs, class_idx)
    ins_scores = get_confidence_fn(ins_imgs, class_idx)

    del_auc = float(np.trapezoid(del_scores, steps_grid))
    ins_auc = float(np.trapezoid(ins_scores, steps_grid))

    return {
        "ratios": steps_grid.tolist(),
        "effective_ratios": effective_ratios,
        "deletion_scores": del_scores.tolist(),
        "insertion_scores": ins_scores.tolist(),
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
    }
