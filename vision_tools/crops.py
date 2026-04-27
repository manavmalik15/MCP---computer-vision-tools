from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .io import png_data_url_from_rgb


def extract_texty_crops(rgb: np.ndarray, max_crops: int = 3) -> dict[str, Any]:
    """
    Heuristic: find dense text regions and return a few crops as PNG data URLs.
    Works well as a "DocVQA helper" by letting the LLM zoom into likely-answer areas.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # binarize (text tends to be dark on light)
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    # connect characters into lines/blocks
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    connected = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=2)

    cnts, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape[:2]
    boxes = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if area < 0.01 * (h * w):
            continue
        if bh < 15 or bw < 60:
            continue
        boxes.append((area, x, y, bw, bh))

    boxes.sort(reverse=True)
    crops = []
    for _, x, y, bw, bh in boxes[:max_crops]:
        pad = 8
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)
        crop = rgb[y0:y1, x0:x1]
        crops.append(
            {
                "bbox_xywh": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
                "png_data_url": png_data_url_from_rgb(crop),
            }
        )

    return {"n_crops": len(crops), "crops": crops}


def extract_plot_area_crop(rgb: np.ndarray) -> dict[str, Any]:
    """
    Heuristic: find the largest inner rectangle with high edge density.
    Useful for chart questions to reduce clutter (titles/legends/whitespace).
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape[:2]
    best = None
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if area < 0.05 * (h * w):
            continue
        # prefer reasonably centered shapes
        cx = x + bw / 2
        cy = y + bh / 2
        center_penalty = abs(cx - w / 2) + abs(cy - h / 2)
        score = area - 0.5 * center_penalty
        if best is None or score > best[0]:
            best = (score, x, y, bw, bh)

    if best is None:
        # fallback: center crop
        x, y, bw, bh = int(w * 0.1), int(h * 0.15), int(w * 0.8), int(h * 0.7)
    else:
        _, x, y, bw, bh = best

    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    crop = rgb[y0:y1, x0:x1]

    return {
        "bbox_xywh": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
        "png_data_url": png_data_url_from_rgb(crop),
    }

