"""Transparent image statistics for grayscale comparison."""
from __future__ import annotations
import numpy as np
import cv2
from skimage.metrics import structural_similarity

def evaluate_gray(gray: np.ndarray, reference: np.ndarray | None = None) -> dict:
    image = np.asarray(gray)
    if image.ndim != 2:
        raise ValueError("Expected a single-channel grayscale image.")
    image = np.clip(image, 0, 255).astype(np.uint8)
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())
    contrast_std = float(image.std())
    edges = cv2.Canny(image, 100, 200)
    edge_density = float(np.count_nonzero(edges) / edges.size)
    result = {
        "Mean intensity": float(image.mean()),
        "Contrast (standard deviation)": contrast_std,
        "Entropy (bits)": entropy,
        "Edge density": edge_density,
    }
    if reference is not None:
        ref = np.asarray(reference)
        if ref.shape == image.shape:
            # SSIM needs a local window. For images smaller than 7x7,
            # report NaN instead of failing the whole evaluation.
            if min(image.shape) >= 7:
                # This compares against the luminosity conversion; it is not
                # an absolute perceptual score or independent ground truth.
                result["SSIM vs luminosity reference"] = float(
                    structural_similarity(ref.astype(np.uint8), image, data_range=255)
                )
            else:
                result["SSIM vs luminosity reference"] = float("nan")
    return result
