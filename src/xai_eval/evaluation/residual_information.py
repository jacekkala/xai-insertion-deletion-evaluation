from __future__ import annotations
import numpy as np


def residual_confidence(
    original_confidence: float,
    post_perturbation_confidence: float,
) -> float:
    """
    Fraction of original confidence retained after perturbation.
    High value = model still recognizes the class → evidence leaked through inpainting.
    """
    if original_confidence <= 0.0:
        return 0.0
    return float(post_perturbation_confidence / original_confidence)


def compute_residual_at_ratio(
    del_scores: np.ndarray,
    ratios: np.ndarray,
    target_ratio: float,
) -> float:
    """Return deletion curve confidence at the step closest to target_ratio."""
    idx = int(np.argmin(np.abs(np.asarray(ratios) - target_ratio)))
    return float(del_scores[idx])
