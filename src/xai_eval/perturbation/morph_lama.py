from __future__ import annotations
import numpy as np
import cv2
from PIL import Image


def perturb(
    image: np.ndarray,
    mask: np.ndarray,
    lama_model,
    context_kernel: int = 9,
    pre_blur: bool = True,
    pre_blur_kernel: int = 21,
    pre_blur_sigma: float = 10.0,
    image_size: int | None = None,
) -> np.ndarray:
    """Apply morphology-guided LaMa inpainting.

    Optional pre-blur modifies the context ring in the image passed to LaMa
    using a Gaussian filter parameterized by `pre_blur_kernel` and `pre_blur_sigma`.
    The final output replaces pixels only inside the explicit inpainting mask.
    Pixels outside the mask remain identical to the original image.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an HxWx3 image, got shape {image.shape}")
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} does not match image shape {image.shape[:2]}")

    context_kernel = int(context_kernel)
    if context_kernel < 1 or context_kernel % 2 == 0:
        raise ValueError(f"context_kernel must be a positive odd integer, got {context_kernel}")

    pre_blur_kernel = int(pre_blur_kernel)
    if pre_blur_kernel < 1 or pre_blur_kernel % 2 == 0:
        raise ValueError(f"pre_blur_kernel must be a positive odd integer, got {pre_blur_kernel}")

    pre_blur_sigma = float(pre_blur_sigma)
    if not np.isfinite(pre_blur_sigma) or pre_blur_sigma <= 0.0:
        raise ValueError(f"pre_blur_sigma must be a positive finite number, got {pre_blur_sigma}")

    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    if mask.max() == 0:
        return image.copy()

    try:
        model_input = image.copy()
        if pre_blur:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (context_kernel, context_kernel))
            context_mask = cv2.dilate(mask, kernel, iterations=1)
            context_ring = (context_mask > 0) & (mask == 0)
            blurred = cv2.GaussianBlur(image, (pre_blur_kernel, pre_blur_kernel), pre_blur_sigma)
            model_input[context_ring] = blurred[context_ring]
        generated = np.asarray(
            lama_model(Image.fromarray(model_input), Image.fromarray(mask)).convert("RGB"),
            dtype=np.uint8,
        )
        if generated.shape[:2] != image.shape[:2]:
            generated = cv2.resize(generated, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        result = image.copy()
        result[mask > 0] = generated[mask > 0]
        return result
    except Exception as exc:
        raise RuntimeError(f"Morph+LaMa failed for effective mask ratio {(mask > 0).mean():.4f}") from exc