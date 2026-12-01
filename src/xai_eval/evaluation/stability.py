from __future__ import annotations
import numpy as np


def delta_tv(curve: np.ndarray) -> float:
    """
    Excess oscillation beyond monotone change.
    ΔTV = Σ|c_i - c_{i-1}| - |c_K - c_0|
    """
    c = np.asarray(curve, dtype=float)
    tv = float(np.sum(np.abs(np.diff(c))))
    monotone = abs(float(c[-1]) - float(c[0]))
    return max(0.0, tv - monotone)


def delta_tv_total(del_curve: np.ndarray, ins_curve: np.ndarray) -> float:
    return delta_tv(del_curve) + delta_tv(ins_curve)
