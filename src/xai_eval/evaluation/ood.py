from __future__ import annotations
import numpy as np


def extract_features(
    model,
    images: list,
    preprocess,
    device,
    layer_hook=None,
) -> np.ndarray:
    """Extract penultimate layer features from a list of uint8 images."""
    import torch
    from PIL import Image

    features = []
    hooks = []

    def _hook(module, input, output):
        features.append(output.detach().cpu().numpy())

    if layer_hook is not None:
        h = layer_hook.register_forward_hook(_hook)
        hooks.append(h)

    model.eval()
    with torch.no_grad():
        for img in images:
            pil = Image.fromarray(img.astype(np.uint8))
            t = preprocess(pil).unsqueeze(0).to(device)
            model(t)

    for h in hooks:
        h.remove()

    return np.concatenate(features, axis=0) if features else np.array([])


def mahalanobis_distance(sample: np.ndarray, ref_mean: np.ndarray, ref_cov_inv: np.ndarray) -> float:
    """Mahalanobis distance from sample to reference distribution."""
    diff = sample - ref_mean
    return float(np.sqrt(diff @ ref_cov_inv @ diff))


def compute_ood_distances(
    perturbed_features: np.ndarray,
    reference_features: np.ndarray,
) -> np.ndarray:
    """
    Compute L2 distance from each perturbed feature to the mean of reference features.
    For a full Mahalanobis implementation, use mahalanobis_distance with precomputed covariance.
    """
    ref_mean = reference_features.mean(axis=0)
    dists = np.linalg.norm(perturbed_features - ref_mean, axis=1)
    return dists
