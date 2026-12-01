from __future__ import annotations
import numpy as np
import cv2


def generate_saliency(
    model=None,
    image=None,
    target_class: int = 0,
    target_layers=None,
    shape: tuple[int, int] = (224, 224),
    seed: int = 42,
    **kwargs,
) -> np.ndarray:
    """
    Random saliency map — negative control baseline.
    Same shape and value range as real XAI methods, but no CNN signal.
    Low-res source (7×7) upsampled to match spatial resolution of GradCAM.
    """
    rng = np.random.RandomState(seed)
    low_res = rng.uniform(0.0, 1.0, (7, 7)).astype(np.float32)
    return cv2.resize(low_res, shape[::-1], interpolation=cv2.INTER_LINEAR)
