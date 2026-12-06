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


def default_resize_size(image_size: int) -> int:
    """Standard ImageNet resize ratio (256 for 224x224 crops)."""
    if image_size < 1:
        raise ValueError(f"image_size must be positive, got {image_size}")
    return int(round(image_size * 256 / 224))


def get_spatial_preprocess(
    image_size: int = 224,
    resize_size: int | None = None,
) -> transforms.Compose:
    """Aspect-ratio-preserving Resize followed by CenterCrop."""
    target_resize = default_resize_size(image_size) if resize_size is None else int(resize_size)
    if target_resize < image_size:
        raise ValueError(
            f"resize_size ({target_resize}) cannot be smaller than image_size ({image_size})."
        )
    return transforms.Compose([
        transforms.Resize(target_resize, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(int(image_size)),
    ])


def get_tensor_preprocess() -> transforms.Compose:
    """Convert an already-cropped RGB PIL image into a normalized ImageNet tensor."""
    return transforms.Compose([
        transforms.ToTensor(),
        IMAGENET_NORMALIZE,
    ])


def get_preprocess(
    image_size: int = 224,
    resize_size: int | None = None,
) -> transforms.Compose:
    """Full ImageNet inference transform: Resize -> CenterCrop -> ToTensor -> Normalize."""
    spatial = get_spatial_preprocess(image_size=image_size, resize_size=resize_size)
    tensor_tf = get_tensor_preprocess()
    return transforms.Compose([*spatial.transforms, *tensor_tf.transforms])


def strip_spatial_transforms(preprocess: transforms.Compose | None) -> transforms.Compose:
    """Return tensor-only transforms for images already cropped to (image_size, image_size)."""
    if preprocess is None:
        return get_tensor_preprocess()
    if isinstance(preprocess, transforms.Compose):
        kept = [
            t for t in preprocess.transforms
            if not isinstance(t, (transforms.Resize, transforms.CenterCrop))
        ]
        return transforms.Compose(kept) if kept else get_tensor_preprocess()
    return preprocess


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
    tensor_tf = strip_spatial_transforms(preprocess)
    tensors = torch.stack([
        tensor_tf(Image.fromarray(im.astype(np.uint8))) for im in imgs_uint8
    ]).to(device)
    with torch.no_grad():
        probs = F.softmax(model(tensors), dim=1)
    return probs[:, class_idx].cpu().numpy()