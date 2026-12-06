from __future__ import annotations
import numpy as np

def _validate_curve(scores, ratios, name):
    y = np.asarray(scores, dtype=float)
    x = np.asarray(ratios, dtype=float)
    if y.ndim != 1 or x.ndim != 1 or len(y) != len(x):
        raise ValueError(f"{name}: scores and ratios must be 1D arrays of equal length")
    if len(y) < 2:
        raise ValueError(f"{name}: at least two curve points are required")
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError(f"{name}: curve contains NaN or infinite values")
    if np.any((x < 0.0) | (x > 1.0)):
        raise ValueError(f"{name}: ratios must remain within [0, 1]")
    if np.any(np.diff(x) < -1e-10):
        raise ValueError(f"{name}: ratios must be non-decreasing")
    return x, y

def curve_auc(scores, ratios, name: str = "curve", normalize: bool = False) -> float:
    """Trapezoidal AUC. With normalize=True the area is divided by the x-span, so curves
    covering different spans (e.g. 'changed' axis) are comparable."""
    x, y = _validate_curve(scores, ratios, name)
    area = float(np.trapezoid(y, x))
    if normalize:
        span = float(x[-1] - x[0])
        if span <= 0:
            raise ValueError(f"{name}: zero x-span, cannot normalize")
        area /= span
    return area

def delta_tv(curve) -> float:
    curve = np.asarray(curve, dtype=float)
    if curve.ndim != 1 or len(curve) < 2 or not np.isfinite(curve).all():
        raise ValueError("Curve must be a finite 1D array with at least two points")
    tv = float(np.sum(np.abs(np.diff(curve))))
    return max(0.0, tv - abs(float(curve[-1] - curve[0])))

def stability_penalized_faithfulness(auc_gap, dtv_total, lambda_: float = 1.0) -> float:
    if not np.isfinite(lambda_) or lambda_ < 0:
        raise ValueError("lambda_ must be finite and non-negative")
    if not np.isfinite(auc_gap) or not np.isfinite(dtv_total) or dtv_total < 0:
        raise ValueError("SPFS inputs must be finite and dtv_total non-negative")
    return float(auc_gap * np.exp(-lambda_ * dtv_total))

def compute_all_metrics(del_curve, ins_curve, del_ratios, ins_ratios=None, lam: float = 1.0) -> dict:
    del_curve = np.asarray(del_curve, dtype=float)
    ins_curve = np.asarray(ins_curve, dtype=float)
    ins_ratios = del_ratios if ins_ratios is None else ins_ratios
    auc_del = curve_auc(del_curve, del_ratios, "deletion")
    auc_ins = curve_auc(ins_curve, ins_ratios, "insertion")
    auc_gap = auc_ins - auc_del
    dtv_del, dtv_ins = delta_tv(del_curve), delta_tv(ins_curve)
    dtv_total = dtv_del + dtv_ins
    return {
        "auc_del": auc_del, "auc_ins": auc_ins, "auc_gap": auc_gap,
        "dtv_del": dtv_del, "dtv_ins": dtv_ins, "dtv_total": dtv_total,
        "spfs": stability_penalized_faithfulness(auc_gap, dtv_total, lam),
    }

def repeated_budget_score_conflicts(scores: np.ndarray, ratios: np.ndarray, tolerance: float = 1e-6) -> int:
    """Count adjacent equal-budget pairs with different confidence scores."""
    scores = np.asarray(scores, dtype=float)
    ratios = np.asarray(ratios, dtype=float)
    _validate_curve(scores, ratios, "repeated_budget_check")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    repeated = np.abs(np.diff(ratios)) <= 1e-10
    different = np.abs(np.diff(scores)) > tolerance
    return int(np.sum(repeated & different))


def compute_multi_axis_metrics(del_curve: np.ndarray, ins_curve: np.ndarray, nominal_ratios: np.ndarray,
                               mask_ratios: np.ndarray, changed_ratios: np.ndarray, ins_ratios: np.ndarray,
                               lam: float = 1.0) -> dict:
    """Calculate Deletion AUC variants without invalidating primary metrics when the changed axis is non-monotonic."""
    del_curve = np.asarray(del_curve, dtype=float)
    ins_curve = np.asarray(ins_curve, dtype=float)
    nominal_ratios = np.asarray(nominal_ratios, dtype=float)
    mask_ratios = np.asarray(mask_ratios, dtype=float)
    changed_ratios = np.asarray(changed_ratios, dtype=float)
    ins_ratios = np.asarray(ins_ratios, dtype=float)

    auc_ins = curve_auc(ins_curve, ins_ratios, "insertion")
    dtv_del = delta_tv(del_curve)
    dtv_ins = delta_tv(ins_curve)
    dtv_total = dtv_del + dtv_ins
    result = {"auc_ins": auc_ins, "dtv_del": dtv_del, "dtv_ins": dtv_ins, "dtv_total": dtv_total}

    for name, ratios in [("nominal", nominal_ratios), ("mask", mask_ratios), ("changed", changed_ratios)]:
        if ratios.ndim != 1 or len(ratios) != len(del_curve):
            raise ValueError(f"deletion_{name}: invalid axis shape")
        if not np.isfinite(ratios).all() or np.any((ratios < 0) | (ratios > 1)):
            raise ValueError(f"deletion_{name}: invalid axis values")

        nonmonotonic = bool(np.any(np.diff(ratios) < -1e-10))
        repeated = int(np.sum(np.abs(np.diff(ratios)) <= 1e-10))
        result[f"deletion_axis_nonmonotonic_{name}"] = nonmonotonic
        result[f"deletion_axis_repeated_{name}"] = repeated
        if not nonmonotonic:
            result[f"deletion_axis_score_conflicts_{name}"] = repeated_budget_score_conflicts(del_curve, ratios)
        else:
            result[f"deletion_axis_score_conflicts_{name}"] = 0
        result[f"deletion_axis_start_{name}"] = float(ratios[0])
        result[f"deletion_axis_end_{name}"] = float(ratios[-1])
        result[f"deletion_axis_span_{name}"] = float(ratios[-1] - ratios[0])

        if nonmonotonic and name != "changed":
            raise ValueError(f"deletion_{name}: primary axis must be non-decreasing")

        if nonmonotonic:
            result[f"auc_del_{name}"] = float("nan")
            result[f"auc_gap_{name}"] = float("nan")
            result[f"spfs_{name}"] = float("nan")
            continue

        auc_del = curve_auc(del_curve, ratios, f"deletion_{name}")
        auc_gap = auc_ins - auc_del
        result[f"auc_del_{name}"] = auc_del
        result[f"auc_gap_{name}"] = auc_gap
        result[f"spfs_{name}"] = stability_penalized_faithfulness(auc_gap, dtv_total, lam)

    return result

def common_budget_auc(scores: np.ndarray, ratios: np.ndarray, common_end: float, tolerance: float = 1e-6) -> float:
    """Calculate normalized Deletion AUC on a shared observed mask-budget interval."""
    scores = np.asarray(scores, dtype=float)
    ratios = np.asarray(ratios, dtype=float)
    if scores.ndim != 1 or ratios.ndim != 1 or len(scores) != len(ratios) or len(scores) < 2:
        raise ValueError("Scores and ratios must be 1D arrays of equal length >= 2")
    if not np.isfinite(scores).all() or not np.isfinite(ratios).all():
        raise ValueError("Scores and ratios must be finite")
    if not np.isfinite(common_end) or not 0 < common_end <= 1:
        raise ValueError("common_end must be in (0, 1]")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if np.any(np.diff(ratios) < 0):
        raise ValueError("Budget ratios must be non-decreasing")
    if ratios[0] != 0.0 or ratios[-1] < common_end:
        raise ValueError("Curve does not cover the requested common interval")
    if repeated_budget_score_conflicts(scores, ratios, tolerance=tolerance):
        raise ValueError("Repeated budgets have conflicting scores")

    unique = np.r_[True, np.diff(ratios) > 0]
    x = ratios[unique]
    y = scores[unique]
    inside = (x > 0) & (x < common_end)
    x_common = np.r_[0.0, x[inside], common_end]
    y_common = np.interp(x_common, x, y)
    return float(np.trapezoid(y_common, x_common) / common_end)
