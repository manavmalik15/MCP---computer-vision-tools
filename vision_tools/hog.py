from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def hog_descriptor(rgb: np.ndarray) -> dict[str, Any]:
    """
    Compute a compact HOG descriptor summary (not a detector).
    Returns a few statistics on the descriptor vector for LLM consumption.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)

    hog = cv2.HOGDescriptor(
        _winSize=(128, 128),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )
    desc = hog.compute(gray).reshape(-1)
    return {
        "length": int(desc.size),
        "mean": float(desc.mean()),
        "std": float(desc.std()),
        "max": float(desc.max()),
        "l2_norm": float(np.linalg.norm(desc)),
    }

