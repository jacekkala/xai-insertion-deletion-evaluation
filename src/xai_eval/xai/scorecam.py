from __future__ import annotations
import numpy as np
import torch
from pytorch_grad_cam import ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

def generate_saliency(model: torch.nn.Module, image: torch.Tensor, target_class: int, target_layers: list, **kwargs) -> np.ndarray:
    """Generate a validated Score-CAM saliency map for the selected class."""
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError(f"Expected image shape [1, C, H, W], got {tuple(image.shape)}")
    if not target_layers:
        raise ValueError("target_layers cannot be empty")
    batch_size = int(kwargs.get("batch_size", 16))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    
    with ScoreCAM(model=model, target_layers=target_layers) as cam:
        cam.batch_size = batch_size
        grayscale = cam(input_tensor=image, targets=[ClassifierOutputTarget(int(target_class))])[0]
    result = np.asarray(grayscale, dtype=np.float32)
    
    if result.shape != tuple(image.shape[-2:]):
        raise ValueError(f"Unexpected CAM shape: {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("Score-CAM contains NaN or infinite values")
    if result.min() < -1e-6 or result.max() > 1.0 + 1e-6:
        raise ValueError("Score-CAM values outside [0, 1]")
    return np.clip(result, 0.0, 1.0)