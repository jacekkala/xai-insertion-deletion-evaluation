"""Single shared insertion/deletion pipeline used by ALL experiment scripts.
 
Replaces the five hand-copied loops (pilot/sanity/ablation/sensitivity/main) that used
different tie-breaking for insertion vs deletion and ignored `use_effective_mask_ratio`.
"""
from __future__ import annotations
from typing import Callable
import numpy as np
from ..perturbation import masks as mask_utils
from .metrics import compute_all_metrics, compute_multi_axis_metrics
 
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
                   n_steps, insertion_background, axis: str = "mask",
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
                                  x, curves["insertion_ratios"])
    metrics["deletion_axis"] = axis
    metrics["max_area_error"] = err
    return metrics, curves


def compute_extended_metrics(
    curves: dict,
    base_metrics: dict,
    *,
    saliency: np.ndarray,
    mask_fn: Callable,
    strategy: str,
    morph_cfg: dict | None = None,
    use_effective_ratio: bool = True,
    effective_ratio_type: str = "mask",
) -> dict:
    """
    Compute multi-axis AUC/stability metrics (nominal, mask, changed) and
    perturbation ratio summaries so every experiment produces a consistent schema.
    """
    if effective_ratio_type not in {"nominal", "mask", "changed"}:
        raise ValueError("effective_ratio_type must be 'nominal', 'mask', or 'changed'.")

    morph_cfg = morph_cfg or {}
    nominal_ratios = np.asarray(curves["nominal_ratios"], dtype=float)
    deletion_mask_ratios = np.asarray(curves["deletion_mask_ratios"], dtype=float)
    deletion_changed_ratios = np.asarray(curves["deletion_changed_ratios"], dtype=float)
    insertion_ratios = np.asarray(curves["insertion_ratios"], dtype=float)
    deletion_scores = np.asarray(curves["deletion_scores"], dtype=float)
    insertion_scores = np.asarray(curves["insertion_scores"], dtype=float)

    context_ratio = 0.0
    if strategy == "morph_lama":
        context_kernel = int(morph_cfg.get("context_kernel", morph_cfg.get("closing_kernel", 9)))
        pre_blur = bool(morph_cfg.get("pre_blur", True))
        context_ratios = [
            mask_utils.context_modified_ratio(
                mask_fn(saliency, float(ratio)),
                context_kernel=context_kernel,
                pre_blur=pre_blur,
            )
            for ratio in nominal_ratios
        ]
        context_ratio = float(np.mean(context_ratios))

    multi_metrics = compute_multi_axis_metrics(
        del_curve=deletion_scores,
        ins_curve=insertion_scores,
        nominal_ratios=nominal_ratios,
        mask_ratios=deletion_mask_ratios,
        changed_ratios=deletion_changed_ratios,
        ins_ratios=insertion_ratios,
    )

    out = dict(base_metrics)
    out.update(multi_metrics)

    if use_effective_ratio and effective_ratio_type == "changed":
        out["auc_del"] = multi_metrics["auc_del_changed"]
        out["auc_gap"] = multi_metrics["auc_gap_changed"]
        out["deletion_axis"] = "changed"

    out["mean_effective_mask_ratio"] = float(deletion_mask_ratios.mean())
    out["mean_changed_ratio"] = float(deletion_changed_ratios.mean())
    out["mean_context_modified_ratio"] = context_ratio
    out["max_effective_mask_ratio"] = float(deletion_mask_ratios.max())
    out["max_changed_ratio"] = float(deletion_changed_ratios.max())
    return out


def build_result_row(
    *,
    img_idx: int,
    img_path: str,
    source_path: str,
    class_name: str,
    imagenet_cls: int,
    pred_cls: int,
    is_correct: bool,
    orig_conf: float,
    architecture: str,
    xai_method: str,
    fill_strategy: str,
    insertion_baseline: str,
    n_steps: int,
    area_matched: bool,
    use_effective_ratio: bool,
    effective_ratio_type: str,
    metrics: dict,
    extra_fields: dict | None = None,
) -> dict:
    """Build a standardized results.csv row shared across all experiment scripts."""
    row = {
        "img_idx": int(img_idx),
        "img_path": img_path,
        "source_path": source_path,
        "class_name": class_name,
        "imagenet_cls": int(imagenet_cls),
        "pred_cls": int(pred_cls),
        "correct": int(is_correct),
        "orig_conf": float(orig_conf),
        "architecture": architecture,
        "xai_method": xai_method,
        "fill_strategy": fill_strategy,
        "insertion_baseline": insertion_baseline,
        "n_steps": int(n_steps),
        "area_matched": bool(area_matched),
        "use_effective_mask_ratio": bool(use_effective_ratio),
        "effective_ratio_type": effective_ratio_type if use_effective_ratio else "nominal",
    }
    if extra_fields:
        row.update(extra_fields)
    row.update(metrics)
    return row