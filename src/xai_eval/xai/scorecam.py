from __future__ import annotations
import numpy as np
import torch
from pytorch_grad_cam import ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def generate_saliency(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_class: int,
    target_layers: list,
    **kwargs,
) -> np.ndarray:
    """Return ScoreCAM saliency map normalized to [0, 1], shape H×W."""
    cam = ScoreCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(target_class)]
    grayscale = cam(input_tensor=image, targets=targets)[0, :]
    return grayscale.astype(np.float32)
