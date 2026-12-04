import numpy as np
import pytest
import torch
from torch import nn
from src.xai_eval.xai import gradcam, gradcam_pp, scorecam



class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(8, 3)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)).flatten(1))


@pytest.fixture
def setup_model():
    torch.manual_seed(42)
    model = TinyCNN().eval()
    image = torch.rand(1, 3, 32, 32)
    return model, image, [model.features[0]]


@pytest.mark.parametrize("module", [gradcam, gradcam_pp, scorecam])
def test_cam_shape_and_range(module, setup_model):
    model, image, layers = setup_model
    saliency = module.generate_saliency(model, image, 1, layers)
    assert saliency.shape == (32, 32)
    assert saliency.dtype == np.float32
    assert np.isfinite(saliency).all()
    assert saliency.min() >= 0
    assert saliency.max() <= 1


@pytest.mark.parametrize("module", [gradcam, gradcam_pp, scorecam])
def test_cam_reproducible(module, setup_model):
    model, image, layers = setup_model
    first = module.generate_saliency(model, image, 1, layers)
    second = module.generate_saliency(model, image, 1, layers)
    np.testing.assert_allclose(first, second, atol=1e-5)


@pytest.mark.parametrize("module", [gradcam, gradcam_pp, scorecam])
def test_cam_rejects_invalid_batch(module, setup_model):
    model, image, layers = setup_model
    with pytest.raises(ValueError, match="Expected image shape"):
        module.generate_saliency(model, image.repeat(2, 1, 1, 1), 1, layers)


@pytest.mark.parametrize("module", [gradcam, gradcam_pp, scorecam])
def test_cam_rejects_empty_layers(module, setup_model):
    model, image, _ = setup_model
    with pytest.raises(ValueError, match="target_layers"):
        module.generate_saliency(model, image, 1, [])