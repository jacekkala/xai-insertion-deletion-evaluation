import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.xai_eval.perturbation.masks import (
    create_top_ratio_mask,
    prepare_morph_mask,
    effective_mask_ratio,
)



def make_saliency(seed=0):
    rng = np.random.RandomState(seed)
    return rng.uniform(0, 1, (224, 224)).astype(np.float32)


def test_raw_mask_zero_ratio():
    sal = make_saliency()
    mask = create_top_ratio_mask(sal, 0.0)
    assert mask.max() == 0


def test_raw_mask_full_ratio():
    sal = make_saliency()
    mask = create_top_ratio_mask(sal, 1.0)
    assert mask.min() == 255


def test_raw_mask_nominal_ratio():
    sal = make_saliency()
    for ratio in [0.1, 0.2, 0.4]:
        mask = create_top_ratio_mask(sal, ratio)
        actual = effective_mask_ratio(mask)
        assert abs(actual - ratio) < 0.02, f"ratio={ratio}, actual={actual}"


def test_morph_mask_larger_or_equal_than_raw():
    sal = make_saliency()
    for ratio in [0.1, 0.2, 0.3]:
        raw = create_top_ratio_mask(sal, ratio)
        morph = prepare_morph_mask(sal, ratio, closing_kernel=9, dilation_kernel=11)
        assert effective_mask_ratio(morph) >= effective_mask_ratio(raw)


def test_larger_kernel_larger_mask():
    sal = make_saliency()
    ratio = 0.2
    morph_small = prepare_morph_mask(sal, ratio, dilation_kernel=3)
    morph_large = prepare_morph_mask(sal, ratio, dilation_kernel=15)
    assert effective_mask_ratio(morph_large) >= effective_mask_ratio(morph_small)


def test_top_k_exact_budget_with_equal_saliency():
    saliency = np.ones((10, 10), dtype=np.float32)
    for ratio in [0.0, 0.1, 0.2, 0.5, 1.0]:
        mask = create_top_ratio_mask(saliency, ratio)
        assert np.count_nonzero(mask) == round(ratio * saliency.size)


def test_top_k_deterministic_with_ties():
    saliency = np.ones((10, 10), dtype=np.float32)
    mask1 = create_top_ratio_mask(saliency, 0.2)
    mask2 = create_top_ratio_mask(saliency, 0.2)
    np.testing.assert_array_equal(mask1, mask2)


def test_top_k_masks_are_nested():
    rng = np.random.default_rng(42)
    saliency = rng.random((32, 32))
    previous = np.zeros_like(saliency, dtype=bool)
    for ratio in np.linspace(0, 1, 21):
        current = create_top_ratio_mask(saliency, ratio) > 0
        assert np.all(previous <= current)
        previous = current
