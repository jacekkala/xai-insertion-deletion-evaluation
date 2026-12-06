"""Single shared insertion/deletion pipeline used by ALL experiment scripts.
 
Replaces the five hand-copied loops (pilot/sanity/ablation/sensitivity/main) that used
different tie-breaking for insertion vs deletion and ignored `use_effective_mask_ratio`.
"""
from __future__ import annotations
from typing import Callable
import numpy as np
from ..perturbation import masks as mask_utils
from .metrics import compute_all_metrics
 
AXES = ("nominal", "mask")
 
 
def make_mask_fn(strategy: str, morph_cfg: dict, area_matched: bool = True) -> Callable:
    """Return mask_fn(saliency, ratio). Every strategy gets the SAME final area when
    area_matched=True (default); morphology only changes the SHAPE of the mask."""
    if strategy in {"morph_lama", "morph"}:
        builder = (mask_utils.prepare_area_matched_morph_mask if area_matched
                   else mask_utils.prepare_morph_mask)
        return lambda sal, r: builder(
            sal, r,
            closing_kernel=morph_cfg.get("closing_kernel", 9),
            dilation_kernel=morph_cfg.get("dilation_kernel", 11),
            use_closing=morph_cfg.get("use_closing", True),
            use_dilation=morph_cfg.get("use_dilation", True),
        )
    return mask_utils.create_top_ratio_mask
 
 
def evaluate_image(*, image, saliency, perturb_fn, mask_fn, get_confidence_fn, class_idx,
                   n_steps, insertion_background, lam=1.0, axis: str = "mask",
                   max_area_error: float = 0.02, ood_fn: Callable | None = None) -> tuple[dict, dict]:
    """Return (metrics, curves). `axis` selects the x-axis of the primary Deletion AUC.
 
    'mask'    : actual masked-pixel fraction (recommended; ~= nominal when area-matched)
    'nominal' : requested ratio
    A guard raises if the achieved mask area deviates from the nominal ratio by more than
    `max_area_error` (absolute), i.e. if area matching silently failed.
    """
    from .insertion_deletion import compute_curves
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}")
    curves = compute_curves(image=image, saliency=saliency, perturb_fn=perturb_fn,
                            mask_fn=mask_fn, get_confidence_fn=get_confidence_fn,
                            class_idx=class_idx, n_steps=n_steps,
                            insertion_background=insertion_background,
                            ood_fn=ood_fn)
    nominal = np.asarray(curves["nominal_ratios"], dtype=float)
    mask_r = np.asarray(curves["deletion_mask_ratios"], dtype=float)
    err = float(np.max(np.abs(mask_r - nominal)))
    curves["max_area_error"] = err
    if axis == "mask" and err > max_area_error:
        raise RuntimeError(
            f"Deletion mask area deviates from nominal ratio by {err:.4f} "
            f"(> {max_area_error}); strategies are not area-matched.")
    x = mask_r if axis == "mask" else nominal
    metrics = compute_all_metrics(curves["deletion_scores"], curves["insertion_scores"],
                                  x, curves["insertion_ratios"], lam=lam)
    metrics["deletion_axis"] = axis
    metrics["max_area_error"] = err
    return metrics, curves
 