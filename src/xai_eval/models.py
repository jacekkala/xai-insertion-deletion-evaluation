from __future__ import annotations
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np

IMAGENETTE_TO_IMAGENET = {
    'n01440764': 0,   'n02102040': 217, 'n02979186': 482,
    'n03000684': 491, 'n03028079': 497, 'n03394916': 566,
    'n03417042': 569, 'n03425413': 571, 'n03445777': 574,
    'n03888257': 701,
}

IMAGENETTE_NAMES = {
    'n01440764': 'tench',         'n02102040': 'springer',   'n02979186': 'cassette',
    'n03000684': 'chainsaw',      'n03028079': 'church',     'n03394916': 'horn',
    'n03417042': 'garbage_truck', 'n03425413': 'gas_pump',
    'n03445777': 'golf_ball',     'n03888257': 'parachute',
}

IMAGENET_NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


def get_preprocess(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        IMAGENET_NORMALIZE,
    ])


def load_model(architecture: str, device: str | torch.device) -> tuple[torch.nn.Module, list]:
    device = torch.device(device)
    if architecture == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        target_layers = [model.layer4[-1]]
    elif architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        target_layers = [model.features[-1]]
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    model = model.to(device).eval()
    return model, target_layers


def get_confidence(
    tensor: torch.Tensor,
    class_idx: int,
    model: torch.nn.Module,
) -> float:
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)
    return float(probs[0, class_idx])


def get_confidence_batch(
    imgs_uint8: list[np.ndarray],
    class_idx: int,
    model: torch.nn.Module,
    preprocess: transforms.Compose,
    device: torch.device,
) -> np.ndarray:
    if not imgs_uint8:
        return np.array([])
    tensors = torch.stack([
        preprocess(Image.fromarray(im.astype(np.uint8))) for im in imgs_uint8
    ]).to(device)
    with torch.no_grad():
        probs = F.softmax(model(tensors), dim=1)
    return probs[:, class_idx].cpu().numpy()
