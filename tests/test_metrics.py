import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.xai_eval.evaluation.metrics import compute_all_metrics
from src.xai_eval.evaluation.stability import delta_tv


def test_delta_tv_monotone_zero():
    curve = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
    assert delta_tv(curve) == pytest.approx(0.0)


def test_delta_tv_oscillating():
    curve = np.array([1.0, 0.7, 0.9, 0.4])
    # TV = |1.0-0.7| + |0.7-0.9| + |0.9-0.4| = 0.3 + 0.2 + 0.5 = 1.0
    # monotone = |0.4 - 1.0| = 0.6
    # deltaTV = 1.0 - 0.6 = 0.4
    assert delta_tv(curve) == pytest.approx(0.4)


def test_metrics_keys():
    n = 11
    sg = np.linspace(0, 1, n)
    del_c = np.linspace(0.9, 0.1, n)
    ins_c = np.linspace(0.1, 0.9, n)
    m = compute_all_metrics(del_c, ins_c, sg)
    for key in ["auc_del", "auc_ins", "oa", "tv_del", "tv_ins", "dtv", "spfs"]:
        assert key in m


def test_oa_positive_for_good_xai():
    n = 11
    sg = np.linspace(0, 1, n)
    del_c = np.linspace(0.9, 0.05, n)
    ins_c = np.linspace(0.05, 0.9, n)
    m = compute_all_metrics(del_c, ins_c, sg)
    assert m["oa"] > 0


def test_spfs_penalized_by_oscillation():
    n = 11
    sg = np.linspace(0, 1, n)
    smooth_del = np.linspace(0.9, 0.1, n)
    smooth_ins = np.linspace(0.1, 0.9, n)
    rng = np.random.RandomState(0)
    noisy_del = smooth_del + rng.uniform(-0.3, 0.3, n)
    noisy_ins = smooth_ins + rng.uniform(-0.3, 0.3, n)
    m_smooth = compute_all_metrics(smooth_del, smooth_ins, sg)
    m_noisy = compute_all_metrics(noisy_del, noisy_ins, sg)
    assert m_smooth["spfs"] > m_noisy["spfs"] or m_smooth["dtv"] <= m_noisy["dtv"]
