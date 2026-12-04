from __future__ import annotations
import cv2
import numpy as np
import torch

def generate_saliency(model=None, image: torch.Tensor | None = None, target_class: int = 0, target_layers=None, shape: tuple[int, int] | None = None, seed: int = 42, sample_id: int = 0, **kwargs) -> np.ndarray:
    """Generate a reproducible image-specific smooth random saliency map."""
    if shape is None:
        shape = tuple(image.shape[-2:]) if image is not None else (224, 224)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(sample_id)]))
    low_res = rng.random((7, 7), dtype=np.float32)
    saliency = cv2.resize(low_res, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    min_value, max_value = float(saliency.min()), float(saliency.max())
    return ((saliency - min_value) / max(max_value - min_value, 1e-12)).astype(np.float32)
