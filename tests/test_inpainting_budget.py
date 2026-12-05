import numpy as np
from PIL import Image
from src.xai_eval.perturbation.lama import perturb as lama_perturb
from src.xai_eval.perturbation.morph_lama import perturb as morph_lama_perturb
from src.xai_eval.perturbation.masks import context_modified_ratio


class FakeLama:
    def __call__(self, image, mask):
        output = np.asarray(image).copy()
        output[:] = 127
        return Image.fromarray(output)

def make_inputs():
    image = np.full((32, 32, 3), 200, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    return image, mask

def test_raw_lama_preserves_pixels_outside_mask():
    image, mask = make_inputs()
    result = lama_perturb(image, mask, FakeLama())
    np.testing.assert_array_equal(result[mask == 0], image[mask == 0])
    assert np.any(result[mask > 0] != image[mask > 0])

def test_morph_lama_preserves_pixels_outside_mask():
    image, mask = make_inputs()
    result = morph_lama_perturb(image, mask, FakeLama(), pre_blur=True)
    np.testing.assert_array_equal(result[mask == 0], image[mask == 0])
    assert np.any(result[mask > 0] != image[mask > 0])

def test_raw_lama_zero_mask_preserves_image():
    image, mask = make_inputs()
    mask[:] = 0
    result = lama_perturb(image, mask, FakeLama())
    np.testing.assert_array_equal(result, image)

def test_morph_lama_zero_mask_preserves_image():
    image, mask = make_inputs()
    mask[:] = 0
    result = morph_lama_perturb(image, mask, FakeLama())
    np.testing.assert_array_equal(result, image)

def test_context_ratio_without_preblur():
    _, mask = make_inputs()
    assert context_modified_ratio(mask, context_kernel=9, pre_blur=False) == 0.0

def test_context_ratio_with_preblur():
    _, mask = make_inputs()
    ratio = context_modified_ratio(mask, context_kernel=9, pre_blur=True)
    assert 0.0 < ratio < 1.0

def test_context_ratio_empty_mask():
    _, mask = make_inputs()
    mask[:] = 0
    assert context_modified_ratio(mask, context_kernel=9, pre_blur=True) == 0.0

def test_context_ratio_full_mask():
    _, mask = make_inputs()
    mask[:] = 255
    assert context_modified_ratio(mask, context_kernel=9, pre_blur=True) == 0.0
