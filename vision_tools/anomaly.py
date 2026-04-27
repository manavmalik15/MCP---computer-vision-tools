from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .ssim_diff import ssim_diff


def anomaly_score_against_reference(rgb: np.ndarray, ref_rgb: np.ndarray) -> dict[str, Any]:
    """
    Simple, explainable anomaly score: SSIM + edge-density delta vs a known-normal reference.
    Intended for industrial inspection (RobustAD/MVTec-style).
    """
    # resize to common size
    h = min(rgb.shape[0], ref_rgb.shape[0])
    w = min(rgb.shape[1], ref_rgb.shape[1])
    a = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    r = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_AREA)

    diff = ssim_diff(a, r)

    def edge_density(x: np.ndarray) -> float:
        g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        e = cv2.Canny(g, 60, 140)
        return float((e > 0).mean())

    ed_a = edge_density(a)
    ed_r = edge_density(r)

    # lower SSIM, higher edge-density delta => more anomalous
    score = float((1.0 - diff["ssim"]) + min(1.0, abs(ed_a - ed_r) * 5.0))

    return {
        "ssim": float(diff["ssim"]),
        "edge_density": ed_a,
        "ref_edge_density": ed_r,
        "anomaly_score": score,
    }

