from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from .io import png_data_url_from_rgb


def template_match(
    rgb: np.ndarray,
    template_rgb: np.ndarray,
    method: Literal["ccorr_normed", "ccoeff_normed", "sqdiff_normed"] = "ccoeff_normed",
) -> dict[str, Any]:
    """
    Template matching via normalized cross-correlation variants.
    Returns best location + score and a heatmap visualization.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tpl = cv2.cvtColor(template_rgb, cv2.COLOR_RGB2GRAY)

    method_map = {
        "ccorr_normed": cv2.TM_CCORR_NORMED,
        "ccoeff_normed": cv2.TM_CCOEFF_NORMED,
        "sqdiff_normed": cv2.TM_SQDIFF_NORMED,
    }
    m = method_map[method]
    res = cv2.matchTemplate(gray, tpl, m)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    if m == cv2.TM_SQDIFF_NORMED:
        best_loc = min_loc
        best_score = float(1.0 - min_val)
    else:
        best_loc = max_loc
        best_score = float(max_val)

    # heatmap
    res_norm = cv2.normalize(res, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(res_norm, cv2.COLORMAP_VIRIDIS)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

    # overlay bbox on original
    h, w = tpl.shape[:2]
    vis = rgb.copy()
    x, y = best_loc
    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 2)

    return {
        "best_score": best_score,
        "best_loc_xy": [int(best_loc[0]), int(best_loc[1])],
        "template_wh": [int(w), int(h)],
        "heatmap_png_data_url": png_data_url_from_rgb(heat_rgb),
        "bbox_overlay_png_data_url": png_data_url_from_rgb(vis),
    }

