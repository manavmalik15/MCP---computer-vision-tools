from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image


def pil_to_rgb_array(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"), dtype=np.uint8)


def rgb_array_to_pil(arr: np.ndarray) -> Image.Image:
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def png_bytes_from_rgb(arr: np.ndarray) -> bytes:
    img = rgb_array_to_pil(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def png_data_url_from_rgb(arr: np.ndarray) -> str:
    b64 = base64.b64encode(png_bytes_from_rgb(arr)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_image(path: str) -> Image.Image:
    return Image.open(path)

