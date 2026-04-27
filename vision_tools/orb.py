from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .io import png_data_url_from_rgb


def orb_keypoints_and_matches(rgb_a: np.ndarray, rgb_b: np.ndarray) -> dict[str, Any]:
    """
    ORB keypoints + brute-force matches. Returns counts and an optional visualization.
    """
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(nfeatures=1000)
    kpa, desa = orb.detectAndCompute(gray_a, None)
    kpb, desb = orb.detectAndCompute(gray_b, None)

    if desa is None or desb is None:
        return {
            "n_keypoints_a": int(len(kpa) if kpa is not None else 0),
            "n_keypoints_b": int(len(kpb) if kpb is not None else 0),
            "n_matches": 0,
            "good_matches": 0,
        }

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(desa, desb)
    matches = sorted(matches, key=lambda m: m.distance)

    good = [m for m in matches[:50] if m.distance < 60]

    vis = cv2.drawMatches(
        rgb_a,
        kpa,
        rgb_b,
        kpb,
        good,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    return {
        "n_keypoints_a": int(len(kpa)),
        "n_keypoints_b": int(len(kpb)),
        "n_matches": int(len(matches)),
        "good_matches": int(len(good)),
        "matches_viz_png_data_url": png_data_url_from_rgb(vis),
    }

