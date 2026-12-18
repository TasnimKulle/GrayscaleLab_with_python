"""RGB-to-grayscale algorithms for PerceptualGrayscaleLab."""
from __future__ import annotations
import numpy as np
import cv2

def _validate_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr

def average_gray(rgb: np.ndarray) -> np.ndarray:
    """Equal contribution from R, G and B."""
    x = _validate_rgb(rgb).astype(np.float32)
    return np.clip(np.mean(x, axis=2), 0, 255).round().astype(np.uint8)

def lightness_gray(rgb: np.ndarray) -> np.ndarray:
    """Average of the maximum and minimum RGB channel."""
    x = _validate_rgb(rgb).astype(np.float32)
    return ((x.max(axis=2) + x.min(axis=2)) / 2).round().astype(np.uint8)

def luminosity_gray(rgb: np.ndarray) -> np.ndarray:
    """BT.601-style weighted RGB luminance approximation."""
    x = _validate_rgb(rgb).astype(np.float32)
    gray = 0.2989*x[..., 0] + 0.5870*x[..., 1] + 0.1140*x[..., 2]
    return np.clip(gray, 0, 255).round().astype(np.uint8)

def opencv_gray(rgb: np.ndarray) -> np.ndarray:
    """OpenCV conversion; OpenCV expects BGR channel order."""
    x = _validate_rgb(rgb)
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)

def svd_weighted_gray(
    rgb: np.ndarray,
    channel: str = "Green",
    weight: float = 3.0,
    divisor: float = 2.0,
) -> np.ndarray:
    """
    Reproduce the paper's per-pixel SVD-norm idea.

    For a single 1x3 RGB row vector, there is at most one non-zero
    singular value. Its Frobenius norm equals the Euclidean norm of
    the weighted RGB vector. Thus sqrt((wR*R)^2+(wG*G)^2+(wB*B)^2)/k
    is mathematically equivalent and avoids running thousands of tiny SVDs.
    """
    x = _validate_rgb(rgb).astype(np.float32)
    if divisor <= 0:
        raise ValueError("The divisor k must be greater than zero.")
    weights = {"Red": [weight, 1.0, 1.0],
               "Green": [1.0, weight, 1.0],
               "Blue": [1.0, 1.0, weight]}
    if channel not in weights:
        raise ValueError("channel must be Red, Green or Blue.")
    w = np.asarray(weights[channel], dtype=np.float32)
    magnitude = np.sqrt(np.sum((x * w) ** 2, axis=2))
    gray = magnitude / float(divisor)
    return np.clip(gray, 0, 255).round().astype(np.uint8)

METHODS = {
    "Average": average_gray,
    "Lightness": lightness_gray,
    "Luminosity": luminosity_gray,
    "OpenCV": opencv_gray,
}
