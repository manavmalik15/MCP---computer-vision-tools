from __future__ import annotations

import base64
import io
from typing import Any, Literal

import numpy as np
from mcp.server.fastmcp import FastMCP
from PIL import Image

from vision_tools import (
    anomaly_score_against_reference,
    extract_plot_area_crop,
    extract_texty_crops,
    gabor_texture_features,
    hog_descriptor,
    orb_keypoints_and_matches,
    simple_segmentation,
    ssim_diff,
    template_match,
)

mcp = FastMCP("Vision Tool Registry")


def _rgb_from_png_b64(png_base64: str) -> np.ndarray:
    raw = base64.b64decode(png_base64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.array(img, dtype=np.uint8)


@mcp.tool()
def gabor_features(image_png_base64: str) -> dict[str, Any]:
    """Gabor texture stats for subtle patterns."""
    rgb = _rgb_from_png_b64(image_png_base64)
    return gabor_texture_features(rgb)


@mcp.tool()
def hog_features(image_png_base64: str) -> dict[str, Any]:
    """HOG descriptor summary (structure/gradients)."""
    rgb = _rgb_from_png_b64(image_png_base64)
    return hog_descriptor(rgb)


@mcp.tool()
def orb_match(image_a_png_base64: str, image_b_png_base64: str) -> dict[str, Any]:
    """ORB keypoints & matches between two images (alignment/retrieval)."""
    a = _rgb_from_png_b64(image_a_png_base64)
    b = _rgb_from_png_b64(image_b_png_base64)
    return orb_keypoints_and_matches(a, b)


@mcp.tool()
def template_match_tool(
    image_png_base64: str,
    template_png_base64: str,
    method: Literal["ccorr_normed", "ccoeff_normed", "sqdiff_normed"] = "ccoeff_normed",
) -> dict[str, Any]:
    """Template matching (normalized cross-correlation) with heatmap + bbox overlay."""
    rgb = _rgb_from_png_b64(image_png_base64)
    tpl = _rgb_from_png_b64(template_png_base64)
    return template_match(rgb, tpl, method=method)


@mcp.tool()
def ssim_diff_tool(image_a_png_base64: str, image_b_png_base64: str) -> dict[str, Any]:
    """SSIM-based difference map for change detection."""
    a = _rgb_from_png_b64(image_a_png_base64)
    b = _rgb_from_png_b64(image_b_png_base64)
    return ssim_diff(a, b)


@mcp.tool()
def segment_tool(
    image_png_base64: str,
    method: Literal["otsu", "canny", "kmeans"] = "otsu",
) -> dict[str, Any]:
    """Simple segmentation producing mask + overlay."""
    rgb = _rgb_from_png_b64(image_png_base64)
    return simple_segmentation(rgb, method=method)


@mcp.tool()
def text_region_crops(image_png_base64: str, max_crops: int = 3) -> dict[str, Any]:
    """Extract a few likely text-region crops (DocVQA helper)."""
    rgb = _rgb_from_png_b64(image_png_base64)
    return extract_texty_crops(rgb, max_crops=max_crops)


@mcp.tool()
def plot_area_crop(image_png_base64: str) -> dict[str, Any]:
    """Extract likely plot-area crop from a chart image (ChartQA helper)."""
    rgb = _rgb_from_png_b64(image_png_base64)
    return extract_plot_area_crop(rgb)


@mcp.tool()
def anomaly_vs_reference(image_png_base64: str, reference_png_base64: str) -> dict[str, Any]:
    """Compute anomaly score against a known-normal reference image (industrial inspection helper)."""
    rgb = _rgb_from_png_b64(image_png_base64)
    ref = _rgb_from_png_b64(reference_png_base64)
    return anomaly_score_against_reference(rgb, ref)


if __name__ == "__main__":
    mcp.run()
