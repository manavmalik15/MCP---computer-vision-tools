from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from .io import png_data_url_from_rgb


def simple_segmentation(
    rgb: np.ndarray,
    method: Literal["otsu", "canny", "kmeans"] = "otsu",
) -> dict[str, Any]:
    """
    Quick-and-dirty region extraction helpers for localization.
    Returns a binary mask + overlay.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if method == "otsu":
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "canny":
        edges = cv2.Canny(gray, 80, 160)
        mask = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    elif method == "kmeans":
        Z = rgb.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        K = 3
        _, labels, centers = cv2.kmeans(Z, K, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        centers = centers.astype(np.uint8)
        seg = centers[labels.flatten()].reshape(rgb.shape)
        # choose the darkest cluster as "foreground" heuristic
        brightness = centers.mean(axis=1)
        fg = int(np.argmin(brightness))
        mask = (labels.reshape((rgb.shape[0], rgb.shape[1])) == fg).astype(np.uint8) * 255
    else:
        raise ValueError(f"unknown method: {method}")

    mask_rgb = np.stack([mask, mask, mask], axis=-1)
    overlay = rgb.copy()
    overlay[mask > 0] = (0.6 * overlay[mask > 0] + 0.4 * np.array([0, 255, 0])).astype(
        np.uint8
    )

    return {
        "method": method,
        "mask_png_data_url": png_data_url_from_rgb(mask_rgb),
        "overlay_png_data_url": png_data_url_from_rgb(overlay),
        "mask_coverage": float((mask > 0).mean()),
    }

