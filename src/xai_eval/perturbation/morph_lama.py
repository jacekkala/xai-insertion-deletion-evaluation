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
    image_size: int = 224,
) -> np.ndarray:
    """
    Morph+LaMa: optional context pre-blur around mask boundary, then LaMa inpainting.

    pre_blur softens the border context so LaMa does not see object edges,
    but only applies to a slightly dilated area — the inpainted region
    remains exactly `mask`, preserving a fair perturbation budget.
    """
    if mask.max() == 0:
        return image.copy()
    try:
        if pre_blur:
            k_ctx = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (context_kernel, context_kernel))
            ctx_mask = cv2.dilate(mask, k_ctx, iterations=1)
            soft_blur = cv2.GaussianBlur(image, (21, 21), 10)
            pre_img = image.copy()
            pre_img[ctx_mask == 255] = soft_blur[ctx_mask == 255]
        else:
            pre_img = image

        pil_img = Image.fromarray(pre_img)
        pil_mask = Image.fromarray(mask)
        result = lama_model(pil_img, pil_mask)
        return np.array(result.resize((image_size, image_size))).astype(np.uint8)
    except Exception as e:
        raise RuntimeError(
            f"Morph+LaMa inpainting failed for mask ratio "
            f"{float((mask > 0).mean()):.4f}"
        ) from e
