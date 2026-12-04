from __future__ import annotations
import numpy as np

def _validate_curve(scores: np.ndarray, ratios: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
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

def curve_auc(scores: np.ndarray, ratios: np.ndarray, name: str = "curve") -> float:
    x, y = _validate_curve(scores, ratios, name)
    return float(np.trapezoid(y, x))

def delta_tv(curve: np.ndarray) -> float:
    curve = np.asarray(curve, dtype=float)
    if curve.ndim != 1 or len(curve) < 2 or not np.isfinite(curve).all():
        raise ValueError("Curve must be a finite 1D array with at least two points")
    tv = float(np.sum(np.abs(np.diff(curve))))
    endpoint = abs(float(curve[-1] - curve[0]))
    return max(0.0, tv - endpoint)

def stability_penalized_faithfulness(auc_gap: float, dtv_total: float, lambda_: float = 1.0) -> float:
    if not np.isfinite(lambda_) or lambda_ < 0:
        raise ValueError("lambda_ must be finite and non-negative")
    if not np.isfinite(auc_gap) or not np.isfinite(dtv_total) or dtv_total < 0:
        raise ValueError("SPFS inputs must be finite and dtv_total non-negative")
    return float(auc_gap * np.exp(-lambda_ * dtv_total))

def compute_all_metrics(del_curve: np.ndarray, ins_curve: np.ndarray, del_ratios: np.ndarray, 
                        ins_ratios: np.ndarray | None = None, lam: float = 1.0) -> dict:
    del_curve = np.asarray(del_curve, dtype=float)
    ins_curve = np.asarray(ins_curve, dtype=float)
    ins_ratios = del_ratios if ins_ratios is None else ins_ratios
    
    auc_del = curve_auc(del_curve, del_ratios, "deletion")
    auc_ins = curve_auc(ins_curve, ins_ratios, "insertion")
    auc_gap = auc_ins - auc_del
    dtv_del = delta_tv(del_curve)
    dtv_ins = delta_tv(ins_curve)
    dtv_total = dtv_del + dtv_ins
    
    return {
        "auc_del": auc_del,
        "auc_ins": auc_ins,
        "auc_gap": auc_gap,
        "dtv_del": dtv_del,
        "dtv_ins": dtv_ins,
        "dtv_total": dtv_total,
        "spfs": stability_penalized_faithfulness(auc_gap, dtv_total, lam)
    }

def compute_multi_axis_metrics(del_curve: np.ndarray, ins_curve: np.ndarray, nominal_ratios: np.ndarray, 
                               mask_ratios: np.ndarray, changed_ratios: np.ndarray, ins_ratios: np.ndarray, lam: float = 1.0) -> dict:
    """Calculate three Deletion AUC variants from one set of model predictions."""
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
    result = {
        "auc_ins": auc_ins,
        "dtv_del": dtv_del,
        "dtv_ins": dtv_ins,
        "dtv_total": dtv_total
    }

    for name, ratios in [("nominal", nominal_ratios), ("mask", mask_ratios), ("changed", changed_ratios)]:
        auc_del = curve_auc(del_curve, ratios, f"deletion_{name}")
        auc_gap = auc_ins - auc_del
        result[f"auc_del_{name}"] = auc_del
        result[f"auc_gap_{name}"] = auc_gap
        result[f"spfs_{name}"] = stability_penalized_faithfulness(auc_gap, dtv_total, lam)
        result[f"deletion_axis_end_{name}"] = float(ratios[-1])

    return result
