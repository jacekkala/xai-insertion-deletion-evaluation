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
    mask_fn: Callable,
    get_confidence_fn: Callable,
    class_idx: int,
    n_steps: int = 21,
    insertion_background: np.ndarray | None = None,
) -> dict:
    """
    Compute deletion and insertion curves.

    Deletion:
        Uses strategy-specific masks and perturbation operator.

    Insertion:
        Uses a common fixed background and raw top-k saliency masks.
        Therefore LaMa/Morph+LaMa affect Deletion, not Insertion.

    Returns both nominal and actually modified area ratios.
    """
    steps_grid = np.linspace(0.0, 1.0, n_steps)
    flat_indices = np.argsort(saliency.ravel())[::-1]
    total_pixels = saliency.size
    h, w = saliency.shape

    if insertion_background is None:
        insertion_background = np.zeros_like(image)

    deletion_images = []
    insertion_images = []
    deletion_mask_ratios = []
    deletion_changed_ratios = []
    insertion_ratios = []

    for ratio in steps_grid:
        # -------------------------
        # DELETION
        # -------------------------
        del_mask = mask_fn(saliency, float(ratio))
        if ratio <= 0.0 or del_mask.max() == 0:
            del_img = image.copy()
        else:
            del_img = perturb_fn(image, del_mask)
        deletion_images.append(del_img)
        deletion_mask_ratios.append(
            mask_utils.effective_mask_ratio(del_mask)
        )
        deletion_changed_ratios.append(
            mask_utils.changed_pixel_ratio(image, del_img)
        )
        # -------------------------
        # INSERTION
        # -------------------------
        k = int(round(float(ratio) * total_pixels))
        ins_mask_flat = np.zeros(total_pixels, dtype=bool)
        if k > 0:
            ins_mask_flat[flat_indices[:k]] = True
        ins_mask = ins_mask_flat.reshape(h, w)
        ins_img = insertion_background.copy()
        ins_img[ins_mask] = image[ins_mask]
        insertion_images.append(ins_img)
        insertion_ratios.append(
            float(ins_mask.mean())
        )

    deletion_scores = get_confidence_fn(
        deletion_images,
        class_idx,
    )
    insertion_scores = get_confidence_fn(
        insertion_images,
        class_idx,
    )

    return {
        "nominal_ratios": steps_grid,
        "deletion_mask_ratios": np.asarray(deletion_mask_ratios),
        "deletion_changed_ratios": np.asarray(deletion_changed_ratios),
        "insertion_ratios": np.asarray(insertion_ratios),
        "deletion_scores": np.asarray(deletion_scores),
        "insertion_scores": np.asarray(insertion_scores),
    }
