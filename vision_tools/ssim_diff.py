from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from .io import png_data_url_from_rgb


def ssim_diff(rgb_a: np.ndarray, rgb_b: np.ndarray) -> dict[str, Any]:
    """
    SSIM difference map for change detection.
    Returns SSIM score and a heatmap + thresholded mask.
    """
    ga = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)

    # make same size if needed
    if ga.shape != gb.shape:
        h = min(ga.shape[0], gb.shape[0])
        w = min(ga.shape[1], gb.shape[1])
        ga = cv2.resize(ga, (w, h), interpolation=cv2.INTER_AREA)
        gb = cv2.resize(gb, (w, h), interpolation=cv2.INTER_AREA)

    score, diff = ssim(ga, gb, full=True)
    # diff in [-1,1] where 1 means identical; convert to "change intensity"
    change = (1.0 - diff) / 2.0
    change_u8 = np.clip(change * 255.0, 0, 255).astype(np.uint8)

    heat = cv2.applyColorMap(change_u8, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

    # simple threshold
    _, mask = cv2.threshold(change_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_rgb = np.stack([mask, mask, mask], axis=-1)

    return {
        "ssim": float(score),
        "heatmap_png_data_url": png_data_url_from_rgb(heat_rgb),
        "mask_png_data_url": png_data_url_from_rgb(mask_rgb),
    }

