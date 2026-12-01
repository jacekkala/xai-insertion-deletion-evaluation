import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.xai_eval.perturbation.masks import create_top_ratio_mask, effective_mask_ratio


def test_zero_ratio_mask_is_all_zeros():
    sal = np.random.uniform(0, 1, (224, 224)).astype(np.float32)
    mask = create_top_ratio_mask(sal, 0.0)
    assert (mask == 0).all(), "Step 0 should produce empty mask"


def test_full_ratio_mask_is_all_ones():
    sal = np.random.uniform(0, 1, (224, 224)).astype(np.float32)
    mask = create_top_ratio_mask(sal, 1.0)
    assert (mask == 255).all(), "Final step should produce full mask"


def test_deletion_step0_is_original():
    from src.xai_eval.perturbation.zeros import perturb
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    mask = create_top_ratio_mask(np.random.uniform(0, 1, (224, 224)).astype(np.float32), 0.0)
    result = perturb(image, mask)
    np.testing.assert_array_equal(result, image)
