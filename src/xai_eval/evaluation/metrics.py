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
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    unique_x, inverse = np.unique(x, return_inverse=True)
    if len(unique_x) != len(x):
        sums = np.zeros(len(unique_x), dtype=float)
        counts = np.zeros(len(unique_x), dtype=int)
        np.add.at(sums, inverse, y)
        np.add.at(counts, inverse, 1)
        x, y = unique_x, sums / counts
    if x[0] < 0.0 or x[-1] > 1.0:
        raise ValueError(f"{name}: ratio axis must remain within [0, 1], got [{x[0]:.4f}, {x[-1]:.4f}]")
    return np.clip(x, 0.0, 1.0), y

def curve_auc(scores: np.ndarray, ratios: np.ndarray, name: str) -> float:
    x, y = _validate_curve(scores, ratios, name)
    return float(np.trapezoid(y, x))

def delta_tv(curve: np.ndarray) -> float:
    curve = np.asarray(curve, dtype=float)
    if curve.ndim != 1 or len(curve) < 2 or not np.isfinite(curve).all():
        raise ValueError("Curve must be a finite 1D array with at least two points")
    total_variation = float(np.sum(np.abs(np.diff(curve))))
    endpoint_change = abs(float(curve[-1] - curve[0]))
    return max(0.0, total_variation - endpoint_change)

def stability_penalized_faithfulness(auc_gap: float, delta_tv_total: float, lambda_: float = 1.0) -> float:
    if lambda_ < 0:
        raise ValueError("lambda_ must be non-negative")
    return float(auc_gap * np.exp(-lambda_ * delta_tv_total))

def compute_all_metrics(del_curve: np.ndarray, ins_curve: np.ndarray, del_ratios: np.ndarray, ins_ratios: np.ndarray | None = None, lam: float = 1.0) -> dict:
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



# def deletion_auc(ratios: np.ndarray, scores: np.ndarray) -> float:
#     return float(np.trapezoid(scores, ratios))


# def insertion_auc(ratios: np.ndarray, scores: np.ndarray) -> float:
#     return float(np.trapezoid(scores, ratios))


# def overall_score(ins_auc: float, del_auc: float) -> float:
#     return ins_auc - del_auc


# def spfs(oa: float, delta_tv: float, lambda_: float = 1.0) -> float:
#     """SPFS: OA penalized exponentially by curve oscillation."""
#     return float(oa * np.exp(-lambda_ * delta_tv))
