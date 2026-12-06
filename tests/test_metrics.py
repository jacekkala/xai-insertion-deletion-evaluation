import numpy as np
import pytest
from src.xai_eval.evaluation.metrics import (
    curve_auc, delta_tv, compute_all_metrics,
    compute_multi_axis_metrics, stability_penalized_faithfulness
)


def test_auc_linear_curve():
    x = np.array([0.0, 0.5, 1.0])
    y = np.array([1.0, 0.5, 0.0])
    assert curve_auc(y, x) == pytest.approx(0.5)

def test_auc_constant_curve():
    x = np.linspace(0, 1, 11)
    y = np.full(11, 0.7)
    assert curve_auc(y, x) == pytest.approx(0.7)

def test_auc_partial_domain():
    x = np.array([0.0, 0.5, 0.8])
    y = np.ones(3)
    assert curve_auc(y, x) == pytest.approx(0.8)

def test_auc_rejects_decreasing_axis():
    x = np.array([0.0, 0.6, 0.4, 1.0])
    y = np.array([1.0, 0.7, 0.5, 0.0])
    with pytest.raises(ValueError, match="non-decreasing"):
        curve_auc(y, x)

def test_auc_rejects_invalid_values():
    with pytest.raises(ValueError, match="NaN or infinite"):
        curve_auc(np.array([1.0, np.nan]), np.array([0.0, 1.0]))

def test_auc_rejects_out_of_range_ratios():
    with pytest.raises(ValueError, match="within"):
        curve_auc(np.array([1.0, 0.0]), np.array([0.0, 1.1]))

def test_auc_repeated_ratios():
    x = np.array([0.0, 0.5, 0.5, 1.0])
    y = np.array([1.0, 0.8, 0.2, 0.0])
    assert curve_auc(y, x) == pytest.approx(0.5)

def test_delta_tv_monotone():
    assert delta_tv(np.array([1.0, 0.8, 0.5, 0.0])) == pytest.approx(0.0)

def test_delta_tv_oscillating():
    assert delta_tv(np.array([1.0, 0.7, 0.9, 0.4])) == pytest.approx(0.4)

def test_spfs_zero_lambda():
    assert stability_penalized_faithfulness(0.5, 0.8, 0.0) == pytest.approx(0.5)

def test_spfs_penalty():
    assert stability_penalized_faithfulness(0.5, 0.8, 1.0) < 0.5

def test_spfs_rejects_negative_lambda():
    with pytest.raises(ValueError):
        stability_penalized_faithfulness(0.5, 0.8, -1.0)

def test_standard_metrics():
    x = np.linspace(0, 1, 11)
    deletion = np.linspace(0.9, 0.1, 11)
    insertion = np.linspace(0.1, 0.9, 11)
    result = compute_all_metrics(deletion, insertion, x)
    assert result["auc_del"] == pytest.approx(0.5)
    assert result["auc_ins"] == pytest.approx(0.5)
    assert result["auc_gap"] == pytest.approx(0.0)
    assert result["dtv_total"] == pytest.approx(0.0)

def test_multi_axis_metrics():
    nominal = np.array([0.0, 0.5, 1.0])
    mask = np.array([0.0, 0.7, 1.0])
    changed = np.array([0.0, 0.4, 0.8])
    deletion = np.array([1.0, 0.5, 0.0])
    insertion = np.array([0.0, 0.5, 1.0])
    result = compute_multi_axis_metrics(deletion, insertion, nominal, mask, changed, nominal)
    assert result["auc_del_nominal"] == pytest.approx(0.5)
    assert result["auc_del_mask"] == pytest.approx(0.6)
    assert result["auc_del_changed"] == pytest.approx(0.4)
    assert result["auc_ins"] == pytest.approx(0.5)
    assert result["deletion_axis_end_changed"] == pytest.approx(0.8)
    assert result["auc_gap_nominal"] == pytest.approx(0.0)
    assert result["auc_gap_mask"] == pytest.approx(-0.1)
    assert result["auc_gap_changed"] == pytest.approx(0.1)

def test_multi_axis_reuses_same_scores():
    x = np.array([0.0, 0.5, 1.0])
    deletion = np.array([0.9, 0.4, 0.1])
    insertion = np.array([0.1, 0.5, 0.9])
    result = compute_multi_axis_metrics(deletion, insertion, x, x, x, x)
    assert result["auc_del_nominal"] == pytest.approx(result["auc_del_mask"])
    assert result["auc_del_mask"] == pytest.approx(result["auc_del_changed"])
    assert result["spfs_nominal"] == pytest.approx(result["spfs_changed"])

def test_changed_axis_nonmonotonic_does_not_invalidate_primary_metrics():
    nominal = np.array([0.0, 0.5, 1.0])
    mask = np.array([0.0, 0.6, 1.0])
    changed = np.array([0.0, 0.7, 0.6])
    deletion = np.array([0.9, 0.5, 0.1])
    insertion = np.array([0.1, 0.5, 0.9])
    result = compute_multi_axis_metrics(deletion, insertion, nominal, mask, changed, nominal)
    assert np.isfinite(result["auc_del_nominal"])
    assert np.isfinite(result["auc_del_mask"])
    assert np.isnan(result["auc_del_changed"])
    assert np.isnan(result["auc_gap_changed"])
    assert np.isnan(result["spfs_changed"])
    assert result["deletion_axis_nonmonotonic_changed"]
    assert result["deletion_axis_repeated_changed"] == 0

def test_changed_axis_partial_domain_is_recorded():
    nominal = np.array([0.0, 0.5, 1.0])
    changed = np.array([0.0, 0.4, 0.8])
    deletion = np.array([1.0, 0.5, 0.0])
    insertion = np.array([0.0, 0.5, 1.0])
    result = compute_multi_axis_metrics(deletion, insertion, nominal, nominal, changed, nominal)
    assert result["deletion_axis_span_changed"] == pytest.approx(0.8)
    assert result["auc_del_changed"] == pytest.approx(0.4)
    assert not result["deletion_axis_nonmonotonic_changed"]

def test_nonmonotonic_mask_axis_is_rejected():
    nominal = np.array([0.0, 0.5, 1.0])
    mask = np.array([0.0, 0.8, 0.7])
    deletion = np.array([1.0, 0.5, 0.0])
    insertion = np.array([0.0, 0.5, 1.0])
    with pytest.raises(ValueError, match="primary axis must be non-decreasing"):
        compute_multi_axis_metrics(deletion, insertion, nominal, mask, nominal, nominal)
