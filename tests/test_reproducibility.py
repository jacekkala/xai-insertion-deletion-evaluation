import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.xai_eval.utils.seeds import set_all_seeds
from src.xai_eval.xai.random_cam import generate_saliency


def test_random_cam_reproducible():
    sal1 = generate_saliency(seed=42)
    sal2 = generate_saliency(seed=42)
    np.testing.assert_array_equal(sal1, sal2)


def test_random_cam_different_seeds():
    sal1 = generate_saliency(seed=42)
    sal2 = generate_saliency(seed=123)
    assert not np.array_equal(sal1, sal2)


def test_set_seeds_reproducible():
    set_all_seeds(42)
    a = np.random.rand(5)
    set_all_seeds(42)
    b = np.random.rand(5)
    np.testing.assert_array_equal(a, b)
