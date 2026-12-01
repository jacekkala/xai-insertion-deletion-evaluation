from __future__ import annotations
import numpy as np


def deletion_auc(ratios: np.ndarray, scores: np.ndarray) -> float:
    return float(np.trapezoid(scores, ratios))


def insertion_auc(ratios: np.ndarray, scores: np.ndarray) -> float:
    return float(np.trapezoid(scores, ratios))


def overall_score(ins_auc: float, del_auc: float) -> float:
    return ins_auc - del_auc


def spfs(oa: float, delta_tv: float, lambda_: float = 1.0) -> float:
    """SPFS: OA penalized exponentially by curve oscillation."""
    return float(oa * np.exp(-lambda_ * delta_tv))


def compute_all_metrics(
    del_curve: np.ndarray,
    ins_curve: np.ndarray,
    steps_grid: np.ndarray,
    lam: float = 1.0,
) -> dict:
    del_c = np.asarray(del_curve, dtype=float)
    ins_c = np.asarray(ins_curve, dtype=float)
    sg = np.asarray(steps_grid, dtype=float)

    auc_del = float(np.trapezoid(del_c, sg))
    auc_ins = float(np.trapezoid(ins_c, sg))
    oa = auc_ins - auc_del

    tv_del = float(np.sum(np.abs(np.diff(del_c))))
    tv_ins = float(np.sum(np.abs(np.diff(ins_c))))
    dtv_del = max(0.0, tv_del - abs(float(del_c[-1]) - float(del_c[0])))
    dtv_ins = max(0.0, tv_ins - abs(float(ins_c[-1]) - float(ins_c[0])))
    dtv = dtv_del + dtv_ins

    return {
        "auc_del": auc_del,
        "auc_ins": auc_ins,
        "oa": oa,
        "tv_del": tv_del,
        "tv_ins": tv_ins,
        "dtv": dtv,
        "spfs": spfs(oa, dtv, lam),
    }
