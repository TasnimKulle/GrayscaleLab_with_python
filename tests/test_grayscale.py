import numpy as np
from src.grayscale import (
    average_gray, lightness_gray, luminosity_gray,
    opencv_gray, svd_weighted_gray
)

def sample():
    return np.array([[[100, 150, 200], [0, 0, 0], [255, 255, 255]]], dtype=np.uint8)

def test_methods_return_2d_uint8():
    image = sample()
    for method in [average_gray, lightness_gray, luminosity_gray, opencv_gray]:
        out = method(image)
        assert out.shape == image.shape[:2]
        assert out.dtype == np.uint8

def test_svd_output_range_and_shape():
    out = svd_weighted_gray(sample(), channel="Green", weight=3, divisor=2)
    assert out.shape == (1, 3)
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255

def test_svd_known_pixel():
    image = np.array([[[100, 150, 200]]], dtype=np.uint8)
    out = svd_weighted_gray(image, channel="Green", weight=3, divisor=2)
    expected = round((100**2 + 450**2 + 200**2) ** 0.5 / 2)
    assert int(out[0, 0]) == expected
